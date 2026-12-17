#ifndef SPECTRAL_COMMON
#define SPECTRAL_COMMON

#define type float
#define align 16

#define MATRIX type *
#define VECTOR type *

// Numero di vicini del grafo K-NN: costante del problema
#define K_NEIGHBORS 8

typedef struct {
  // ---------------- Ingresso ----------------
  MATRIX DS; // dataset (N x D)
  // ---------------- Uscita ----------------
  MATRIX Y; // i c autovettori dominanti (N x c, row-major)
  // ---------------- Parametri e dimensioni ----------------
  int N;         // numero di righe del dataset
  int D;         // numero di colonne/feature del dataset
  int c;         // numero di cluster (= numero di autovettori)
  int eig_iters; // numero di iterazioni T per il calcolo degli autovettori
  int silent;    // modalita' silenziosa

  // ---------------- Strutture intermedie ----------------
  int *nn_id;    // indici dei K vicini (N x K)
  type *nn_dist; // distanze al quadrato dei K vicini (N x K)

  int *row_ptr; // CSR row_ptr (N + 1)
  int *col_idx; // CSR col_idx (nnz)
  type *val;    // CSR val (nnz)
  int nnz;      // numero di elementi non nulli
} params;

#endif
