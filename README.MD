# Projeto 01 — Implementação Paralela do Algoritmo K-Means

Implementação do algoritmo de clusterização **K-Means** em linguagem **C**, desenvolvido para a disciplina de **Computação Paralela** (PUC Minas — 2026/2). O projeto compara o desempenho e a escalabilidade de três versões sobre uma base de dados real:

1. **Sequencial (CPU):** linha de base (*baseline*) implementada em `kmeans_seq.c`.
2. **Paralela em CPU (OpenMP):** paralelização multicore avaliada com 1, 2, 4, 8, 16 e 32 threads *(em desenvolvimento)*.
3. **Paralela em GPU (CUDA):** aceleração em placa de vídeo *(em desenvolvimento)*.

---

## Sobre a Aplicação e Decisões Técnicas

O **K-Means** é um algoritmo de aprendizado não supervisionado que agrupa $N$ amostras de $D$ dimensões em $K$ clusters, representando cada grupo pelo seu **centroide** (média aritmética das coordenadas dos pontos atribuídos a ele).

O ciclo iterativo segue quatro etapas:
1. **Inicialização (Método de Forgy):** sorteia $K$ pontos reais e distintos da base como centroides iniciais, evitando clusters vazios na primeira rodada. Utiliza semente fixa (`42`) para garantir que as versões sequencial, OpenMP e CUDA iniciem exatamente do mesmo estado.
2. **Atribuição (*Assignment*):** calcula a distância de cada ponto até todos os $K$ centroides e associa o ponto ao mais próximo.
3. **Atualização (*Update*):** recalcula a posição de cada centroide como a média dos pontos pertencentes ao seu cluster.
4. **Convergência:** repete os passos 2 e 3 até que nenhum ponto mude de cluster ou até atingir o limite máximo de iterações.

### Otimizações e Preparação para Paralelização
* **Memória contígua em vetores 1D (*row-major*):** os pontos ($N \times D$) e centroides ($K \times D$) são armazenados em blocos contínuos na RAM, acessados via `i * n_dimensoes + j`. Isso melhora a localidade de cache na CPU e permite cópias diretas via `cudaMemcpy` na GPU.
* **Distância Euclidiana ao quadrado:** elimina chamadas a `sqrt()` e `pow()`, preservando exatamente o mesmo centroide mais próximo com menor custo computacional.
* **Medição de tempo real (*wall-clock*):** usa `timespec_get()` (padrão C11) em vez de `clock()`, separando o tempo de leitura de disco (I/O) do tempo efetivo de processamento do K-Means.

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

### Versão Sequencial (`kmeans_seq.c`)

Compile com otimização `-O3` e padrão C11 (GCC no Linux/PARCODE ou MSYS2 UCRT64 no Windows):

```bash
gcc -O3 -std=c11 kmeans_seq.c -o kmeans_seq -lm
```

O executável aceita até 4 parâmetros posicionais na linha de comando (todos opcionais):

| Posição | Parâmetro | Padrão | Descrição |
| :---: | :--- | :---: | :--- |
| 1 | `caminho_csv` | `SUSY.csv` | Caminho para o arquivo da base SUSY |
| 2 | `n_pontos` | `100000` | Quantidade de linhas ($N$) a carregar |
| 3 | `k` | `16` | Quantidade de clusters ($K$) |
| 4 | `max_iteracoes` | `100` | Limite máximo de iterações |

**Teste rápido de validação:**
```bash
./kmeans_seq SUSY.csv 50000 16 100
```

**Execução de benchmark (carga pesada $\ge$ 10s na versão sequencial):**
```bash
./kmeans_seq SUSY.csv 2000000 32 100
```

---

## Tempos de Execução e Speedup

Os tempos abaixo referem-se exclusivamente ao processamento do algoritmo K-Means (excluindo I/O de disco), utilizando os mesmos parâmetros de entrada e semente fixa (`42`) em todas as versões.

| Versão | Configuração | Tempo (s) | Speedup |
| :--- | :--- | :---: | :---: |
| Sequencial | 1 thread (CPU) | — | 1.00x |
| OpenMP | 1 thread | — | — |
| OpenMP | 2 threads | — | — |
| OpenMP | 4 threads | — | — |
| OpenMP | 8 threads | — | — |
| OpenMP | 16 threads | — | — |
| OpenMP | 32 threads | — | — |
| CUDA | GPU | — | — |