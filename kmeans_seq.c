#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <float.h>
#include <time.h>

//---| ESTRUTURA DE DADOS E ALOCAÇÃO DE MEMÓRIA |---

// Os vetores pontos (N*D) e centroides (K*D) sao matrizes "achatadas" em 1D
// para manter os dados continuos na memoria (melhor cache na CPU e copia direta na GPU).
// Para acessar a coluna 'j' do ponto 'i', usamos o indice: (i * n_dimensoes + j).
typedef struct {
    int k;              // K: quantidade de clusters
    int n_pontos;       // N: total de amostras (linhas do dataset)
    int n_dimensoes;    // D: total de atributos/colunas por amostra

    double *pontos;     // Vetor 1D de tamanho N * D (coordenadas de todos os pontos)
    double *centroides; // Vetor 1D de tamanho K * D (coordenadas dos K centroides)
    int *rotulos;       // Vetor 1D de tamanho N (ID do cluster de cada ponto: 0 ate K-1)
} KMeansData;

// Aloca dinamicamente os vetores do K-Means e inicializa os rotulos
KMeansData criar_kmeans(int n_pontos, int n_dimensoes, int k) {
    KMeansData dados;
    dados.n_pontos = n_pontos;
    dados.n_dimensoes = n_dimensoes;
    dados.k = k;

    // Cast para (size_t) evita integer overflow ao multiplicar N * D em datasets grandes
    dados.pontos     = (double *)malloc((size_t)n_pontos * n_dimensoes * sizeof(double));
    dados.centroides = (double *)malloc((size_t)k * n_dimensoes * sizeof(double));
    dados.rotulos    = (int *)malloc((size_t)n_pontos * sizeof(int));

    if (!dados.pontos || !dados.centroides || !dados.rotulos) {
        fprintf(stderr, "Erro: falha ao alocar memoria para o K-Means.\n");
        exit(EXIT_FAILURE);
    }

    // Percorre todos os pontos marcando como -1 (sem cluster) para garantir que
    // todos mudem na 1a iteracao e o algoritmo nao pare antes da hora
    for (int i = 0; i < n_pontos; i++) {
        dados.rotulos[i] = -1;
    }

    return dados;
}

// Libera a memoria alocada na heap e zera os ponteiros
void liberar_kmeans(KMeansData *dados) {
    free(dados->pontos);
    free(dados->centroides);
    free(dados->rotulos);

    dados->pontos = NULL;
    dados->centroides = NULL;
    dados->rotulos = NULL;
}

//---| LEITURA DOS DADOS REAIS E INICIALIZAÇÃO DOS CENTROIDES |---

// Le ate dados->n_pontos linhas do arquivo SUSY.csv (sem cabecalho).
// Usa fgets() para ler a linha inteira e strtod() para converter cada numero em double
// (suportando notacao cientifica). A coluna 0 (classe real) e descartada por ser nao supervisionado.
void carregar_susy_csv(const char *caminho_arquivo, KMeansData *dados) {
    FILE *arquivo = fopen(caminho_arquivo, "r");
    if (!arquivo) {
        fprintf(stderr, "Erro: nao foi possivel abrir o arquivo '%s'.\n", caminho_arquivo);
        exit(EXIT_FAILURE);
    }

    char linha[4096]; // Buffer para armazenar uma linha inteira do CSV por vez
    int i = 0;

    // Le linha por linha ate atingir n_pontos ou o fim do arquivo
    while (i < dados->n_pontos && fgets(linha, sizeof(linha), arquivo) != NULL) {
        char *ptr = linha; // Aponta para o inicio do proximo numero na linha
        char *fim = NULL;  // strtod() faz 'fim' apontar para o caractere logo apos o numero

        // 1) Le e descarta a coluna 0 (rotulo real da SUSY: 0.0 ou 1.0)
        strtod(ptr, &fim);
        if (*fim == ',') {
            fim++; // Pula a virgula para chegar na primeira feature
        }
        ptr = fim;

        // 2) Percorre as D colunas numericas da linha e grava na posicao linear (i * D + j)
        for (int j = 0; j < dados->n_dimensoes; j++) {
            double valor = strtod(ptr, &fim);
            dados->pontos[(size_t)i * dados->n_dimensoes + j] = valor;

            if (*fim == ',') {
                fim++; // Avanca apos a virgula para o proximo numero
            }
            ptr = fim;
        }

        i++;
    }

    // Caso o arquivo tenha menos linhas do que o solicitado, ajusta n_pontos para o total lido
    if (i < dados->n_pontos) {
        fprintf(stderr, "Aviso: lidos apenas %d pontos do arquivo.\n", i);
        dados->n_pontos = i;
    }

    fclose(arquivo);
}

// Escolhe K pontos reais e distintos do dataset como centroides iniciais (Metodo de Forgy),
// evitando que um centroide nasca em uma regiao vazia do espaco
void inicializar_centroides(KMeansData *dados, unsigned int semente) {
    srand(semente); // Semente fixa garante a mesma inicializacao em Sequencial, OpenMP e CUDA

    int *escolhidos = (int *)malloc((size_t)dados->k * sizeof(int));
    if (!escolhidos) {
        fprintf(stderr, "Erro: falha ao alocar memoria para indices iniciais.\n");
        exit(EXIT_FAILURE);
    }

    // Para cada um dos K centroides, sorteia um ponto ainda nao escolhido
    for (int c = 0; c < dados->k; c++) {
        int idx_ponto;
        int repetido;

        // Repete o sorteio caso o indice ja tenha sido usado por outro centroide
        do {
            // No Windows, RAND_MAX e apenas 32767 (15 bits). Deslocar o primeiro rand() em 15 bits
            // e combinar com um segundo amplia o sorteio para suportar milhoes de linhas
            unsigned long long aleatorio =
                ((unsigned long long)rand() << 15) ^ (unsigned long long)rand();
            idx_ponto = (int)(aleatorio % dados->n_pontos);

            repetido = 0;
            // Verifica se idx_ponto ja esta na lista de pontos sorteados anteriormente
            for (int anterior = 0; anterior < c; anterior++) {
                if (escolhidos[anterior] == idx_ponto) {
                    repetido = 1;
                    break;
                }
            }
        } while (repetido);

        escolhidos[c] = idx_ponto;

        // Copia as D coordenadas do ponto sorteado para o centroide 'c'
        for (int j = 0; j < dados->n_dimensoes; j++) {
            dados->centroides[(size_t)c * dados->n_dimensoes + j] =
                dados->pontos[(size_t)idx_ponto * dados->n_dimensoes + j];
        }
    }

    free(escolhidos);
}

//---| CÁLCULO DA DISTÂNCIA E ATRIBUIÇÃO DE CLUSTERS |---

// Calcula o quadrado da distancia Euclidiana: soma de (ponto[j] - centroide[j])^2.
// Nao usamos sqrt() nem pow() pois a distancia ao quadrado preserva qual centroide e o
// mais proximo e evita operacoes matematicas lentas repetidas milhoes de vezes.
double calcular_distancia_quadrada(const double *ponto, const double *centroide, int n_dimensoes) {
    double soma = 0.0;

    // Acumula o quadrado da diferenca em cada uma das D dimensoes
    for (int j = 0; j < n_dimensoes; j++) {
        double diferenca = ponto[j] - centroide[j];
        soma += diferenca * diferenca;
    }

    return soma;
}

// Atribui cada ponto ao centroide mais proximo e retorna quantos pontos mudaram de cluster
int atribuir_clusters(KMeansData *dados) {
    int mudancas = 0;
    int n = dados->n_pontos;
    int d = dados->n_dimensoes;
    int k = dados->k;

    // Percorre todos os N pontos de forma independente (principal trecho a paralelizar)
    for (int i = 0; i < n; i++) {
        // Ponteiro direto para o inicio das D coordenadas do ponto 'i'
        const double *ponto_atual = &dados->pontos[(size_t)i * d];

        // Comeca com DBL_MAX (maior double possivel) para garantir substituicao no 1o centroide
        double menor_distancia = DBL_MAX;
        int melhor_cluster = 0;

        // Calcula a distancia do ponto atual ate todos os K centroides e guarda o mais proximo
        for (int c = 0; c < k; c++) {
            const double *centroide_atual = &dados->centroides[(size_t)c * d];
            double dist = calcular_distancia_quadrada(ponto_atual, centroide_atual, d);

            if (dist < menor_distancia) {
                menor_distancia = dist;
                melhor_cluster = c;
            }
        }

        // Atualiza o rotulo apenas se o ponto trocou de cluster e contabiliza a mudanca
        if (dados->rotulos[i] != melhor_cluster) {
            dados->rotulos[i] = melhor_cluster;
            mudancas++;
        }
    }

    return mudancas;
}

//---| RECÁLCULO DOS CENTROIDES |---

// Reposiciona cada centroide para a media aritmetica dos pontos atribuidos ao seu cluster
void atualizar_centroides(KMeansData *dados) {
    int n = dados->n_pontos;
    int d = dados->n_dimensoes;
    int k = dados->k;

    // Usa calloc() para alocar os acumuladores ja inicializados com zero
    double *somas = (double *)calloc((size_t)k * d, sizeof(double));
    int *contagens = (int *)calloc((size_t)k, sizeof(int));

    if (!somas || !contagens) {
        fprintf(stderr, "Erro: falha ao alocar memoria para atualizar centroides.\n");
        free(somas);
        free(contagens);
        exit(EXIT_FAILURE);
    }

    // 1) Percorre todos os pontos acumulando suas coordenadas e a contagem no cluster correspondente
    // (Atencao ao paralelizar: threads diferentes podem somar no mesmo cluster -> race condition)
    for (int i = 0; i < n; i++) {
        int cluster = dados->rotulos[i];
        contagens[cluster]++;

        // Soma cada dimensao do ponto 'i' no acumulador do seu cluster
        for (int j = 0; j < d; j++) {
            somas[(size_t)cluster * d + j] += dados->pontos[(size_t)i * d + j];
        }
    }

    // 2) Percorre os K clusters calculando a nova posicao media (soma / quantidade de pontos)
    for (int c = 0; c < k; c++) {
        // Evita divisao por zero (NaN) caso algum cluster fique vazio; se vazio, mantem a posicao
        if (contagens[c] > 0) {
            for (int j = 0; j < d; j++) {
                dados->centroides[(size_t)c * d + j] =
                    somas[(size_t)c * d + j] / contagens[c];
            }
        }
    }

    free(somas);
    free(contagens);
}

//---| CONTROLE DE CONVERGÊNCIA, MEDIÇÃO DE TEMPO E MAIN |---

// Retorna o tempo real transcorrido (wall-clock) em segundos.
// Usa timespec_get() em vez de clock() porque clock() soma o tempo de todas as threads no Linux.
double tempo_atual_segundos(void) {
    struct timespec ts;
    timespec_get(&ts, TIME_UTC);
    return (double)ts.tv_sec + (double)ts.tv_nsec / 1e9;
}

// Executa o ciclo principal do K-Means (atribuir -> atualizar) ate convergir ou atingir max_iteracoes
int executar_kmeans(KMeansData *dados, int max_iteracoes) {
    int iteracao = 0;

    // Repete as iteracoes; encerra imediatamente se nenhum ponto mudar de cluster (mudancas == 0)
    for (iteracao = 1; iteracao <= max_iteracoes; iteracao++) {
        int mudancas = atribuir_clusters(dados);

        if (mudancas == 0) {
            printf("Convergencia atingida na iteracao %d!\n", iteracao);
            return iteracao;
        }

        atualizar_centroides(dados);
    }

    printf("Limite maximo de %d iteracoes atingido.\n", max_iteracoes);
    return max_iteracoes;
}

// Conta quantos pontos ficaram em cada cluster e exibe um resumo para validar OpenMP/CUDA depois
void imprimir_resumo(const KMeansData *dados) {
    int *contagens = (int *)calloc((size_t)dados->k, sizeof(int));
    if (!contagens) return;

    // Conta o total de pontos atribuidos a cada cluster
    for (int i = 0; i < dados->n_pontos; i++) {
        contagens[dados->rotulos[i]]++;
    }

    printf("\n--- Distribuicao dos Pontos por Cluster ---\n");
    // Exibe a contagem e as 3 primeiras coordenadas de cada centroide final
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

// Coordena parametros, leitura do arquivo, execucao do K-Means e medicao dos tempos
int main(int argc, char *argv[]) {
    // Valores padrao (podem ser sobrescritos via linha de comando sem precisar recompilar)
    const char *caminho_csv = "SUSY.csv";
    int n_pontos      = 100000;
    int n_dimensoes   = 18;     // Base SUSY possui 18 features numericas
    int k             = 16;     // Numero de clusters
    int max_iteracoes = 100;    // Limite de seguranca caso pontos de fronteira fiquem oscilando
    unsigned int semente = 42;  // Fixa para garantir mesma inicializacao no OpenMP e CUDA

    if (argc >= 2) caminho_csv   = argv[1];
    if (argc >= 3) n_pontos      = atoi(argv[2]);
    if (argc >= 4) k             = atoi(argv[3]);
    if (argc >= 5) max_iteracoes = atoi(argv[4]);

    printf("=== K-Means Sequencial (SUSY) ===\n");
    printf("Arquivo: %s | N = %d | D = %d | K = %d | Max Iter = %d\n\n",
           caminho_csv, n_pontos, n_dimensoes, k, max_iteracoes);

    KMeansData dados = criar_kmeans(n_pontos, n_dimensoes, k);

    // 1) Mede separadamente o tempo de leitura de disco (I/O), pois nao entra no speedup paralelo
    double inicio_io = tempo_atual_segundos();
    carregar_susy_csv(caminho_csv, &dados);
    double fim_io = tempo_atual_segundos();
    printf("Leitura do CSV concluida em %.4f segundos.\n", fim_io - inicio_io);

    // 2) Inicializa os K centroides
    inicializar_centroides(&dados, semente);

    // 3) Mede apenas o tempo de processamento do algoritmo K-Means
    double inicio_exec = tempo_atual_segundos();
    int total_iter = executar_kmeans(&dados, max_iteracoes);
    double fim_exec = tempo_atual_segundos();

    printf("Tempo de execucao do K-Means: %.4f segundos (%d iteracoes).\n",
           fim_exec - inicio_exec, total_iter);

    // 4) Mostra resumo para conferencia de corretude
    imprimir_resumo(&dados);

    liberar_kmeans(&dados);
    return 0;
}