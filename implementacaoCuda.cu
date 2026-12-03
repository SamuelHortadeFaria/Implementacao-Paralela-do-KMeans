/*
 * ============================================================================
 *  K-Means em CUDA (GPU) - Base de dados SUSY (UCI)
 * ============================================================================
 *
 *  TEMPOS DE EXECUCAO
 *    Configuracao: SUSY.csv | N = 2000000 | D = 18 | K = 32 | 100 iteracoes
 *                  semente = 42 (Forgy)
 *
 *    CUDA : Google Colab, GPU Tesla T4 (40 SMs, sm_75), 256 threads/bloco
 *           (media de 3 execucoes)

 *
 *    Versao                          | Tempo K-Means (s) | Speedup vs Seq
 *    --------------------------------+-------------------+---------------
 *    Sequencial (1 thread)           |      56.2909      |     1.00x
 *    OpenMP  1 thread                |      54.0670      |     1.04x
 *    OpenMP  2 threads               |      35.7700      |     1.57x
 *    OpenMP  4 threads               |      19.7220      |     2.85x
 *    OpenMP  8 threads               |      10.6940      |     5.26x
 *    OpenMP 16 threads               |       9.2440      |     6.09x
 *    OpenMP 32 threads               |       8.6330      |     6.52x
 *    CUDA (somente kernels)          |       2.7502      |    20.47x
 *    CUDA (total c/ transp. e copias)|       3.0092      |    18.71x
 *
 *    Execucoes do CUDA (kernels / total, em s):
 *      1) 2.7490 / 3.0213    2) 2.7589 / 3.0188    3) 2.7427 / 2.9876
 *
 *    - "Somente kernels": 100 iteracoes medidas com cudaEvent.
 *    - "Total": inclui transposicao na CPU, cudaMalloc, copias CPU<->GPU,
 *      iteracoes e copia dos resultados de volta.
 *    - A leitura do CSV (7.6 a 10.4 s no Colab) fica FORA de todas as medicoes,
 *      igual as versoes sequencial e OpenMP.
 *    - Sequencial/OpenMP e CUDA foram medidos em maquinas diferentes.
 *
 *    Teste extra (N = 5000000, K = 16, 100 iteracoes, T4, media de 3 execucoes):
 *      3.84 s (somente kernels) | 4.51 s (total)
 *
 * ----------------------------------------------------------------------------
 *  COMPILACAO:
 *    nvcc -O3 -arch=sm_75 implementacaoCuda.cu -o kmeans_cuda
 *    (sm_75 = Tesla T4. Troque pela arquitetura da sua GPU:
 *     sm_70 = V100, sm_80 = A100, sm_86 / sm_89 = GPUs mais novas)
 *
 *  EXECUCAO:
 *    ./kmeans_cuda SUSY.csv <n_pontos> <k> <max_iteracoes>
 *    ex.: ./kmeans_cuda SUSY.csv 2000000 32 100
 *
 * ----------------------------------------------------------------------------
 *  RESUMO DAS MUDANCAS EM RELACAO A VERSAO SEQUENCIAL
 * ----------------------------------------------------------------------------
 *  Leitura do CSV, inicializacao dos centroides (Forgy, semente 42) e o
 *  criterio de parada sao IDENTICOS a versao sequencial, para que os
 *  resultados possam ser comparados diretamente.
 *
 *  PARTES QUE PERMANECEM SERIAIS: leitura do CSV, inicializacao de Forgy,
 *  transposicao dos pontos na CPU, laco de iteracoes (dependencia entre
 *  iteracoes: a iteracao t+1 usa os centroides da t) e teste de convergencia.
 *
 *  [CUDA-1] Os pontos sao copiados para a GPU UMA unica vez, antes do laco.
 *           Durante as iteracoes so trafegam 4 bytes (contador de mudancas).
 *  [CUDA-2] Os pontos sao TRANSPOSTOS (N x D -> D x N) antes da copia.
 *           Assim, threads vizinhas (pontos i, i+1, ...) leem enderecos
 *           vizinhos para a mesma dimensao j -> acesso COALESCIDO a memoria.
 *  [CUDA-3] atribuir_clusters() virou o kernel kernel_atribuir_clusters:
 *           1 thread por ponto (o laco "for i < n" da sequencial foi
 *           substituido pelo indice global da thread). Os centroides (K*D
 *           doubles) sao copiados para a memoria compartilhada (shared) de
 *           cada bloco, pois todos os pontos leem os mesmos centroides.
 *  [CUDA-4] O contador "mudancas" e reduzido por bloco com
 *           __syncthreads_count() e apenas 1 atomicAdd por bloco e feito
 *           na memoria global (evita milhoes de atomicos).
 *  [CUDA-5] atualizar_centroides() foi dividido em 2 kernels:
 *           a) kernel_acumular_somas: cada bloco acumula somas/contagens
 *              parciais em memoria shared (atomicos rapidos na shared) e no
 *              fim soma o resultado parcial no vetor global (poucos atomicos
 *              globais). Isso resolve a race condition apontada no codigo
 *              sequencial ("threads diferentes somando no mesmo cluster").
 *              Reducao em 3 niveis: thread (grid-stride loop) -> bloco
 *              (shared) -> grid (global).
 *           b) kernel_dividir_centroides: 1 thread por (cluster, dimensao)
 *              calcula soma / contagem. Cluster vazio mantem a posicao.
 *  [CUDA-6] Como a ordem das somas em ponto flutuante muda com os atomicos,
 *           os centroides podem diferir da versao sequencial nas ultimas
 *           casas decimais (comportamento esperado).
 * ============================================================================
 */

#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <chrono>
#include <cuda_runtime.h>

// Numero de threads por bloco usado nos kernels
#define THREADS_POR_BLOCO 256

// [CUDA] Macro para verificar erro de qualquer chamada da API CUDA
#define CUDA_CHECK(chamada)                                                   \
    do {                                                                      \
        cudaError_t erro = (chamada);                                         \
        if (erro != cudaSuccess) {                                            \
            fprintf(stderr, "Erro CUDA em %s:%d -> %s\n", __FILE__, __LINE__, \
                    cudaGetErrorString(erro));                                \
            exit(EXIT_FAILURE);                                               \
        }                                                                     \
    } while (0)

//---| ESTRUTURA DE DADOS E ALOCAÇÃO DE MEMÓRIA (igual a sequencial) |---

typedef struct {
    int k;              // K: quantidade de clusters
    int n_pontos;       // N: total de amostras
    int n_dimensoes;    // D: atributos por amostra

    double *pontos;     // N * D (na CPU, layout linha a linha)
    double *centroides; // K * D
    int *rotulos;       // N
} KMeansData;

KMeansData criar_kmeans(int n_pontos, int n_dimensoes, int k) {
    KMeansData dados;
    dados.n_pontos = n_pontos;
    dados.n_dimensoes = n_dimensoes;
    dados.k = k;

    dados.pontos     = (double *)malloc((size_t)n_pontos * n_dimensoes * sizeof(double));
    dados.centroides = (double *)malloc((size_t)k * n_dimensoes * sizeof(double));
    dados.rotulos    = (int *)malloc((size_t)n_pontos * sizeof(int));

    if (!dados.pontos || !dados.centroides || !dados.rotulos) {
        fprintf(stderr, "Erro: falha ao alocar memoria para o K-Means.\n");
        exit(EXIT_FAILURE);
    }

    // -1 garante que todos os pontos "mudem" na 1a iteracao
    for (int i = 0; i < n_pontos; i++) {
        dados.rotulos[i] = -1;
    }

    return dados;
}

void liberar_kmeans(KMeansData *dados) {
    free(dados->pontos);
    free(dados->centroides);
    free(dados->rotulos);
    dados->pontos = NULL;
    dados->centroides = NULL;
    dados->rotulos = NULL;
}

//---| LEITURA DOS DADOS REAIS E INICIALIZAÇÃO (igual a sequencial) |---

void carregar_susy_csv(const char *caminho_arquivo, KMeansData *dados) {
    FILE *arquivo = fopen(caminho_arquivo, "r");
    if (!arquivo) {
        fprintf(stderr, "Erro: nao foi possivel abrir o arquivo '%s'.\n", caminho_arquivo);
        exit(EXIT_FAILURE);
    }

    char linha[4096];
    int i = 0;

    while (i < dados->n_pontos && fgets(linha, sizeof(linha), arquivo) != NULL) {
        char *ptr = linha;
        char *fim = NULL;

        // Descarta a coluna 0 (classe real)
        strtod(ptr, &fim);
        if (*fim == ',') fim++;
        ptr = fim;

        for (int j = 0; j < dados->n_dimensoes; j++) {
            double valor = strtod(ptr, &fim);
            dados->pontos[(size_t)i * dados->n_dimensoes + j] = valor;
            if (*fim == ',') fim++;
            ptr = fim;
        }
        i++;
    }

    if (i < dados->n_pontos) {
        fprintf(stderr, "Aviso: lidos apenas %d pontos do arquivo.\n", i);
        dados->n_pontos = i;
    }

    fclose(arquivo);
}

// Mesma inicializacao de Forgy com semente fixa -> mesmos centroides iniciais da sequencial
void inicializar_centroides(KMeansData *dados, unsigned int semente) {
    srand(semente);

    int *escolhidos = (int *)malloc((size_t)dados->k * sizeof(int));
    if (!escolhidos) {
        fprintf(stderr, "Erro: falha ao alocar memoria para indices iniciais.\n");
        exit(EXIT_FAILURE);
    }

    for (int c = 0; c < dados->k; c++) {
        int idx_ponto;
        int repetido;
        do {
            unsigned long long aleatorio =
                ((unsigned long long)rand() << 15) ^ (unsigned long long)rand();
            idx_ponto = (int)(aleatorio % dados->n_pontos);

            repetido = 0;
            for (int anterior = 0; anterior < c; anterior++) {
                if (escolhidos[anterior] == idx_ponto) {
                    repetido = 1;
                    break;
                }
            }
        } while (repetido);

        escolhidos[c] = idx_ponto;

        for (int j = 0; j < dados->n_dimensoes; j++) {
            dados->centroides[(size_t)c * dados->n_dimensoes + j] =
                dados->pontos[(size_t)idx_ponto * dados->n_dimensoes + j];
        }
    }

    free(escolhidos);
}

//---| ATOMICADD PARA DOUBLE |---

// [CUDA] atomicAdd(double*) nativo so existe a partir de sm_60 (Pascal).
// Para GPUs mais antigas, implementamos com atomicCAS (compare-and-swap).
__device__ inline double atomic_add_double(double *endereco, double valor) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 600
    unsigned long long int *addr_ull = (unsigned long long int *)endereco;
    unsigned long long int antigo = *addr_ull, esperado;
    do {
        esperado = antigo;
        antigo = atomicCAS(addr_ull, esperado,
                           __double_as_longlong(valor + __longlong_as_double(esperado)));
    } while (esperado != antigo);
    return __longlong_as_double(antigo);
#else
    return atomicAdd(endereco, valor);
#endif
}

//---| KERNEL 1: ATRIBUIÇÃO DE CLUSTERS (substitui atribuir_clusters) |---

// [CUDA-3] Cada thread processa UM ponto (o laco "for i < n" da sequencial
// foi substituido pelo indice global da thread).
// pontos_T esta transposto: a dimensao j do ponto i fica em pontos_T[j * n + i].
__global__ void kernel_atribuir_clusters(const double *__restrict__ pontos_T,
                                         const double *__restrict__ centroides,
                                         int *__restrict__ rotulos,
                                         int *__restrict__ mudancas,
                                         int n, int d, int k) {
    // [CUDA-3] Centroides copiados para memoria shared do bloco (K*D doubles).
    // Todas as threads leem o mesmo centroide ao mesmo tempo -> broadcast, sem conflito.
    extern __shared__ double s_centroides[];
    for (int t = threadIdx.x; t < k * d; t += blockDim.x) {
        s_centroides[t] = centroides[t];
    }
    __syncthreads();

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int mudou = 0;

    // Sem "return" antecipado: todas as threads precisam chegar no __syncthreads_count abaixo
    if (i < n) {
        double menor_distancia = DBL_MAX;
        int melhor_cluster = 0;

        for (int c = 0; c < k; c++) {
            double soma = 0.0;
            // [CUDA-2] Leitura coalescida: threads vizinhas leem posicoes vizinhas
            for (int j = 0; j < d; j++) {
                double diferenca = pontos_T[(size_t)j * n + i] - s_centroides[c * d + j];
                soma += diferenca * diferenca;
            }
            if (soma < menor_distancia) {
                menor_distancia = soma;
                melhor_cluster = c;
            }
        }

        if (rotulos[i] != melhor_cluster) {
            rotulos[i] = melhor_cluster;
            mudou = 1;
        }
    }

    // [CUDA-4] Conta quantas threads do bloco tiveram mudanca (reducao feita pelo hardware)
    // e faz apenas UM atomicAdd global por bloco.
    int total_bloco = __syncthreads_count(mudou);
    if (threadIdx.x == 0 && total_bloco > 0) {
        atomicAdd(mudancas, total_bloco);
    }
}

//---| KERNEL 2: ACUMULAÇÃO DAS SOMAS POR CLUSTER (1a parte de atualizar_centroides) |---

// [CUDA-5a] Cada bloco percorre parte dos pontos (grid-stride loop) acumulando em
// vetores PRIVADOS do bloco na memoria shared. Ao final, cada bloco soma seu parcial
// no vetor global. Isso troca N*D atomicos globais por (n_blocos * K*D) atomicos.
__global__ void kernel_acumular_somas(const double *__restrict__ pontos_T,
                                      const int *__restrict__ rotulos,
                                      double *__restrict__ somas,
                                      int *__restrict__ contagens,
                                      int n, int d, int k) {
    extern __shared__ double s_memoria[];
    double *s_somas = s_memoria;              // K * D doubles
    int *s_contagens = (int *)&s_somas[k * d]; // K ints (logo apos as somas)

    // Zera os acumuladores do bloco
    for (int t = threadIdx.x; t < k * d; t += blockDim.x) s_somas[t] = 0.0;
    for (int t = threadIdx.x; t < k; t += blockDim.x) s_contagens[t] = 0;
    __syncthreads();

    // Grid-stride loop: cada thread processa os pontos i, i + total_threads, ...
    int passo = blockDim.x * gridDim.x;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += passo) {
        int cluster = rotulos[i];
        atomicAdd(&s_contagens[cluster], 1);
        for (int j = 0; j < d; j++) {
            // Atomico na shared resolve a race condition entre threads do mesmo bloco
            atomic_add_double(&s_somas[cluster * d + j], pontos_T[(size_t)j * n + i]);
        }
    }
    __syncthreads();

    // Soma o resultado parcial do bloco no acumulador global
    for (int t = threadIdx.x; t < k * d; t += blockDim.x) {
        if (s_somas[t] != 0.0) atomic_add_double(&somas[t], s_somas[t]);
    }
    for (int t = threadIdx.x; t < k; t += blockDim.x) {
        if (s_contagens[t] > 0) atomicAdd(&contagens[t], s_contagens[t]);
    }
}

//---| KERNEL 3: NOVA POSIÇÃO DOS CENTROIDES (2a parte de atualizar_centroides) |---

// [CUDA-5b] Uma thread por elemento (cluster c, dimensao j) do vetor de centroides
__global__ void kernel_dividir_centroides(double *__restrict__ centroides,
                                          const double *__restrict__ somas,
                                          const int *__restrict__ contagens,
                                          int d, int k) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t < k * d) {
        int c = t / d;
        // Cluster vazio mantem a posicao anterior (evita divisao por zero), igual a sequencial
        if (contagens[c] > 0) {
            centroides[t] = somas[t] / contagens[c];
        }
    }
}

//---| CONTROLE DE CONVERGÊNCIA E MEDIÇÃO DE TEMPO |---

// Tempo de parede (wall-clock) em segundos
double tempo_atual_segundos(void) {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// Ponteiros dos vetores na memoria da GPU
typedef struct {
    double *pontos_T;   // D * N (transposto)
    double *centroides; // K * D
    int *rotulos;       // N
    double *somas;      // K * D
    int *contagens;     // K
    int *mudancas;      // 1
} DadosGPU;

// [CUDA-1] Aloca a memoria na GPU e copia os dados uma unica vez
DadosGPU enviar_para_gpu(const KMeansData *dados) {
    int n = dados->n_pontos, d = dados->n_dimensoes, k = dados->k;
    DadosGPU g;

    // [CUDA-2] Transpoe N x D -> D x N na CPU para acesso coalescido na GPU
    double *pontos_T = (double *)malloc((size_t)n * d * sizeof(double));
    if (!pontos_T) {
        fprintf(stderr, "Erro: falha ao alocar vetor transposto.\n");
        exit(EXIT_FAILURE);
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < d; j++)
            pontos_T[(size_t)j * n + i] = dados->pontos[(size_t)i * d + j];

    CUDA_CHECK(cudaMalloc(&g.pontos_T, (size_t)n * d * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g.centroides, (size_t)k * d * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g.rotulos, (size_t)n * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g.somas, (size_t)k * d * sizeof(double)));
    CUDA_CHECK(cudaMalloc(&g.contagens, (size_t)k * sizeof(int)));
    CUDA_CHECK(cudaMalloc(&g.mudancas, sizeof(int)));

    CUDA_CHECK(cudaMemcpy(g.pontos_T, pontos_T, (size_t)n * d * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.centroides, dados->centroides, (size_t)k * d * sizeof(double), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(g.rotulos, dados->rotulos, (size_t)n * sizeof(int), cudaMemcpyHostToDevice));

    free(pontos_T);
    return g;
}

void liberar_gpu(DadosGPU *g) {
    cudaFree(g->pontos_T);
    cudaFree(g->centroides);
    cudaFree(g->rotulos);
    cudaFree(g->somas);
    cudaFree(g->contagens);
    cudaFree(g->mudancas);
}

// Laco principal do K-Means, agora disparando kernels na GPU
int executar_kmeans_gpu(DadosGPU *g, int n, int d, int k, int max_iteracoes) {
    // Configuracao do kernel de atribuicao: 1 thread por ponto
    int blocos_pontos = (n + THREADS_POR_BLOCO - 1) / THREADS_POR_BLOCO;
    size_t shared_atribuir = (size_t)k * d * sizeof(double);

    // Configuracao do kernel de acumulacao: grade limitada (alguns blocos por SM),
    // para que cada bloco processe muitos pontos e faca poucos atomicos globais
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
    int blocos_acumular = prop.multiProcessorCount * 8;
    if (blocos_acumular > blocos_pontos) blocos_acumular = blocos_pontos;
    size_t shared_acumular = (size_t)k * d * sizeof(double) + (size_t)k * sizeof(int);

    // Configuracao do kernel de divisao: 1 thread por elemento K*D
    int blocos_centroides = (k * d + THREADS_POR_BLOCO - 1) / THREADS_POR_BLOCO;

    for (int iteracao = 1; iteracao <= max_iteracoes; iteracao++) {
        // --- Passo 1: atribuicao (equivale a atribuir_clusters) ---
        CUDA_CHECK(cudaMemset(g->mudancas, 0, sizeof(int)));
        kernel_atribuir_clusters<<<blocos_pontos, THREADS_POR_BLOCO, shared_atribuir>>>(
            g->pontos_T, g->centroides, g->rotulos, g->mudancas, n, d, k);
        CUDA_CHECK(cudaGetLastError());

        // Unica transferencia por iteracao: 4 bytes para testar a convergencia na CPU
        int mudancas = 0;
        CUDA_CHECK(cudaMemcpy(&mudancas, g->mudancas, sizeof(int), cudaMemcpyDeviceToHost));

        if (mudancas == 0) {
            printf("Convergencia atingida na iteracao %d!\n", iteracao);
            return iteracao;
        }

        // --- Passo 2: recalculo dos centroides (equivale a atualizar_centroides) ---
        // cudaMemset substitui o calloc() da versao sequencial
        CUDA_CHECK(cudaMemset(g->somas, 0, (size_t)k * d * sizeof(double)));
        CUDA_CHECK(cudaMemset(g->contagens, 0, (size_t)k * sizeof(int)));

        kernel_acumular_somas<<<blocos_acumular, THREADS_POR_BLOCO, shared_acumular>>>(
            g->pontos_T, g->rotulos, g->somas, g->contagens, n, d, k);
        CUDA_CHECK(cudaGetLastError());

        kernel_dividir_centroides<<<blocos_centroides, THREADS_POR_BLOCO>>>(
            g->centroides, g->somas, g->contagens, d, k);
        CUDA_CHECK(cudaGetLastError());
    }

    printf("Limite maximo de %d iteracoes atingido.\n", max_iteracoes);
    return max_iteracoes;
}

// Mesmo resumo da versao sequencial, para conferir a corretude
void imprimir_resumo(const KMeansData *dados) {
    int *contagens = (int *)calloc((size_t)dados->k, sizeof(int));
    if (!contagens) return;

    for (int i = 0; i < dados->n_pontos; i++) {
        contagens[dados->rotulos[i]]++;
    }

    printf("\n--- Distribuicao dos Pontos por Cluster ---\n");
    for (int c = 0; c < dados->k; c++) {
        printf("Cluster %2d: %7d pontos | Centroide[0..2] = (%.4f, %.4f, %.4f)\n",
               c,
               contagens[c],
               dados->centroides[(size_t)c * dados->n_dimensoes + 0],
               dados->centroides[(size_t)c * dados->n_dimensoes + 1],
               dados->centroides[(size_t)c * dados->n_dimensoes + 2]);
    }

    free(contagens);
}

//---| MAIN |---

int main(int argc, char *argv[]) {
    const char *caminho_csv = "SUSY.csv";
    int n_pontos      = 2000000;
    int n_dimensoes   = 18;
    int k             = 32;
    int max_iteracoes = 100;
    unsigned int semente = 42;

    if (argc >= 2) caminho_csv   = argv[1];
    if (argc >= 3) n_pontos      = atoi(argv[2]);
    if (argc >= 4) k             = atoi(argv[3]);
    if (argc >= 5) max_iteracoes = atoi(argv[4]);

    // [CUDA] Mostra qual GPU sera usada
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("=== K-Means CUDA (SUSY) ===\n");
    printf("GPU: %s (%d SMs)\n", prop.name, prop.multiProcessorCount);
    printf("Arquivo: %s | N = %d | D = %d | K = %d | Max Iter = %d\n\n",
           caminho_csv, n_pontos, n_dimensoes, k, max_iteracoes);

    KMeansData dados = criar_kmeans(n_pontos, n_dimensoes, k);

    // 1) Leitura do disco (fora da medicao de speedup, igual a sequencial)
    double inicio_io = tempo_atual_segundos();
    carregar_susy_csv(caminho_csv, &dados);
    double fim_io = tempo_atual_segundos();
    printf("Leitura do CSV concluida em %.4f segundos.\n", fim_io - inicio_io);

    // 2) Mesmos centroides iniciais da versao sequencial
    inicializar_centroides(&dados, semente);

    // [CUDA] Inicializa o contexto da GPU antes de medir o tempo
    // (a 1a chamada CUDA pode levar centenas de ms e distorceria a medicao)
    CUDA_CHECK(cudaFree(0));

    // 3) Tempo TOTAL: copias CPU->GPU + iteracoes + copia GPU->CPU
    double inicio_total = tempo_atual_segundos();

    DadosGPU g = enviar_para_gpu(&dados);

    // Tempo apenas do laco do K-Means (kernels), medido com eventos CUDA
    cudaEvent_t ev_inicio, ev_fim;
    CUDA_CHECK(cudaEventCreate(&ev_inicio));
    CUDA_CHECK(cudaEventCreate(&ev_fim));
    CUDA_CHECK(cudaEventRecord(ev_inicio));

    int total_iter = executar_kmeans_gpu(&g, dados.n_pontos, n_dimensoes, k, max_iteracoes);

    CUDA_CHECK(cudaEventRecord(ev_fim));
    CUDA_CHECK(cudaEventSynchronize(ev_fim));
    float ms_kernels = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&ms_kernels, ev_inicio, ev_fim));

    // Traz de volta os resultados finais para a CPU
    CUDA_CHECK(cudaMemcpy(dados.centroides, g.centroides,
                          (size_t)k * n_dimensoes * sizeof(double), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(dados.rotulos, g.rotulos,
                          (size_t)dados.n_pontos * sizeof(int), cudaMemcpyDeviceToHost));

    double fim_total = tempo_atual_segundos();

    printf("Tempo do K-Means na GPU (somente iteracoes): %.4f segundos (%d iteracoes).\n",
           ms_kernels / 1000.0, total_iter);
    printf("Tempo total CUDA (com transposicao e copias): %.4f segundos.\n",
           fim_total - inicio_total);

    // 4) Resumo para comparar com a sequencial / OpenMP
    imprimir_resumo(&dados);

    CUDA_CHECK(cudaEventDestroy(ev_inicio));
    CUDA_CHECK(cudaEventDestroy(ev_fim));
    liberar_gpu(&g);
    liberar_kmeans(&dados);
    return 0;
}
