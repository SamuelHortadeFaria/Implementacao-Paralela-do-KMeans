# Projeto 01 — Implementação Paralela do Algoritmo K-Means

Implementação do algoritmo de clusterização **K-Means** em linguagem **C**, desenvolvido para a disciplina de **Computação Paralela** (PUC Minas — 2026/2). O projeto compara o desempenho e a escalabilidade de três versões sobre uma base de dados real:

1. **Sequencial (CPU):** linha de base (*baseline*) implementada em `kmeans_seq.c`.
2. **Paralela em CPU (OpenMP):** paralelização multicore implementada em `kmeans_omp.c`, avaliada com 1, 2, 4, 8, 16 e 32 threads.
3. **Paralela em GPU (CUDA):** implementada em `implementacaoCuda.cu`.

---

## Sobre a Aplicação e Decisões Técnicas

O **K-Means** é um algoritmo de aprendizado não supervisionado que agrupa $N$ amostras de $D$ dimensões em $K$ clusters, representando cada grupo pelo seu **centroide** (média aritmética das coordenadas dos pontos atribuídos a ele).

O ciclo iterativo segue quatro etapas:
1. **Inicialização (Método de Forgy):** sorteia $K$ pontos reais e distintos da base como centroides iniciais, evitando clusters vazios na primeira rodada. Utiliza semente fixa (`42`) para garantir que as versões sequencial, OpenMP e CUDA iniciem exatamente do mesmo estado.
2. **Atribuição (*Assignment*):** calcula a distância de cada ponto até todos os $K$ centroides e associa o ponto ao mais próximo.
3. **Atualização (*Update*):** recalcula a posição de cada centroide como a média dos pontos pertencentes ao seu cluster.
4. **Convergência:** repete os passos 2 e 3 até que nenhum ponto mude de cluster ou até atingir o limite máximo de iterações.

### Otimizações e Estratégia de Paralelização
* **Memória contígua em vetores 1D (*row-major*):** os pontos ($N \times D$) e centroides ($K \times D$) são armazenados em blocos contínuos na RAM, acessados via `i * n_dimensoes + j`. Isso melhora a localidade de cache na CPU e permite cópias diretas via `cudaMemcpy` na GPU.
* **Distância Euclidiana ao quadrado:** elimina chamadas a `sqrt()` e `pow()`, preservando exatamente o mesmo centroide mais próximo com menor custo computacional.
* **Medição de tempo real (*wall-clock*):** utiliza `timespec_get()` (C11) na versão sequencial e `omp_get_wtime()` na versão OpenMP, medindo o tempo de leitura de disco (I/O) separadamente do processamento do algoritmo.
* **Paralelização OpenMP (`kmeans_omp.c`):**
  * **Atribuição (`atribuir_clusters`):** paralelizada com `#pragma omp parallel for reduction(+:mudancas) schedule(static)`, dividindo os $N$ pontos uniformemente entre as threads sem condição de corrida no contador de mudanças.
  * **Atualização (`atualizar_centroides`):** utiliza acumuladores privados por thread (`somas_locais` e `contagens_locais`) dentro de `#pragma omp parallel`, evitando travamentos a cada ponto e realizando apenas uma redução final em `#pragma omp critical` de tamanho $K \times D$.

  * **Paralelização CUDA (`implementacaoCuda.cu`):**
  * **Transferência única:** os pontos vão para a GPU uma só vez, antes do laço. Por iteração trafegam apenas 4 bytes (contador de mudanças).
  * **Transposição ($N \times D \rightarrow D \times N$):** garante acesso coalescido à memória global, pois threads vizinhas leem endereços vizinhos.
  * **Atribuição (`kernel_atribuir_clusters`):** 1 thread por ponto. Os centroides ficam na memória compartilhada (shared) de cada bloco. A contagem de mudanças usa `__syncthreads_count()` e um único `atomicAdd` por bloco.
  * **Atualização (`kernel_acumular_somas` + `kernel_dividir_centroides`):** redução hierárquica em 3 níveis (thread via grid-stride loop, bloco via atômicos em shared, grid via atômicos globais), o que evita a condição de corrida na soma por cluster. Um segundo kernel divide soma por contagem.
  * **Partes seriais:** leitura do CSV, inicialização de Forgy, transposição na CPU, laço de iterações (há dependência entre iterações) e teste de convergência.
  * **Nota numérica:** a ordem das somas com atômicos em ponto flutuante varia, então os centroides podem diferir da sequencial nas últimas casas decimais.

---

## Base de Dados (SUSY)

O projeto utiliza a base real **SUSY** (*Supersymmetry*) do [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/279/susy), composta por **5.000.000 de instâncias** de simulações de colisões de partículas.

* O arquivo `SUSY.csv` não possui cabeçalho e contém **19 colunas numéricas** separadas por vírgula.
* A **coluna 0** (rótulo da classe: `0.0` ou `1.0`) é descartada durante a leitura por se tratar de um algoritmo não supervisionado.
* As **18 colunas restantes** ($D = 18$) são atributos cinemáticos e físicos já normalizados.

### Como baixar a base localmente

**Via navegador (Windows/Linux):** acesse a página da base SUSY no UCI, clique em **Download** para obter `SUSY.csv.gz` (~880 MB) e extraia `SUSY.csv` na pasta raiz do repositório.

---

## Compilação e Execução

Compile ambas as versões com o mesmo nível de otimização (`-O3`) no GCC (Linux/PARCODE ou MSYS2 UCRT64 no Windows) para garantir uma comparação justa de *speedup*.

### 1. Versão Sequencial (`kmeans_seq.c`)

```bash
gcc -O3 -std=c11 kmeans_seq.c -o kmeans_seq -lm
```

**Exemplos de execução:**
```bash
# Teste rápido
./kmeans_seq SUSY.csv 50000 16 100

# Benchmark com tempo maior de 10s
./kmeans_seq SUSY.csv 2000000 32 100
```

### 2. Versão Paralela em CPU — OpenMP (`kmeans_omp.c`)

```bash
gcc -O3 -fopenmp -std=c11 kmeans_omp.c -o kmeans_omp -lm
```

**Exemplos de execução:**
```bash
# Benchmark completo para 1, 2, 4, 8, 16 e 32 threads lendo o CSV apenas uma vez
./kmeans_omp SUSY.csv 2000000 32 100

# Executa com uma quantidade específica de threads (5° parâmetro)
./kmeans_omp SUSY.csv 2000000 32 100 8
```
### 3. Versão Paralela em GPU — CUDA (`implementacaoCuda.cu`)

```bash
nvcc -O3 -arch=sm_75 implementacaoCuda.cu -o kmeans_cuda
./kmeans_cuda SUSY.csv 2000000 32 100
```

`sm_75` corresponde à Tesla T4. Use `sm_80` para A100 e `sm_86`/`sm_89` para GPUs mais novas.

**No Google Colab:** ative a GPU em *Ambiente de execução*, suba `SUSY.csv.gz` e o `.cu`, descompacte com `!gunzip -k SUSY.csv.gz` e rode os comandos acima com `!` na frente.

### Parâmetros de Linha de Comando

| Posição | Parâmetro | Padrão | Aplicável a | Descrição |
| :---: | :--- | :---: | :---: | :--- |
| 1 | `caminho_csv` | `SUSY.csv` | Seq / OMP / CUDA| Caminho para o arquivo da base SUSY |
| 2 | `n_pontos` | `100000` | Seq / OMP / CUDA | Quantidade de linhas ($N$) a carregar |
| 3 | `k` | `16` | Seq / OMP / CUDA | Quantidade de clusters ($K$) |
| 4 | `max_iteracoes` | `100` | Seq / OMP / CUDA| Limite máximo de iterações |
| 5 | `num_threads` | `0` | Apenas OMP | `0` executa 1..32 threads; valor $> 0$ fixa a contagem |

O CUDA não recebe `num_threads`: usa 256 threads por bloco (constante no código).
---

## Tempos de Execução, Speedup e Eficiência

* **Configuração do benchmark:** `SUSY.csv` | $N = 2.000.000$ | $D = 18$ | $K = 32$ | `max_iteracoes = 100` | `semente = 42`.
* **Tempo de leitura de disco (I/O, excluído da tabela):** ~8,09s (Sequencial) / ~8,32s (OpenMP).
* **Validação de corretude:** a distribuição dos 2.000.000 de pontos e as coordenadas finais de todos os 32 clusters foram **100% idênticas** entre as versões sequencial e OpenMP.
* **Tempos CUDA:** média de 3 execuções (kernels: 2.7490 / 2.7589 / 2.7427 s; total: 3.0213 / 3.0188 / 2.9876 s). 

| Versão | Configuração | Tempo (s) | Speedup (vs. Seq) | Eficiência |
| :--- | :--- | :---: | :---: | :---: |
| Sequencial | 1 thread (CPU) | 56.2909 | 1.00x | 100.0% |
| OpenMP | 1 thread | 54.0670 | 1.04x | 104.1% |
| OpenMP | 2 threads | 35.7700 | 1.57x | 78.7% |
| OpenMP | 4 threads | 19.7220 | 2.85x | 71.4% |
| OpenMP | 8 threads | 10.6940 | 5.26x | 65.8% |
| OpenMP | 16 threads | 9.2440 | 6.09x | 38.1% |
| OpenMP | 32 threads | 8.6330 | 6.52x | 20.4% |
| CUDA (somente kernels) | Tesla T4, 256 thr/bloco | 2.7502 | 20.47x | — |
| CUDA (total c/ transposição e cópias) | Tesla T4, 256 thr/bloco | 3.0092 | 18.71x | — |


### Alunos
* Gabriela de Assis dos Reis
* Samuel Horta Faria
* Suzane Lemos de Lima
