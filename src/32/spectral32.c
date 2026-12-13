#include "common.h"
#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <xmmintrin.h>

/*
 *	knngraph
 *	========
 *
 *	Per ogni punto del dataset calcola i K vicini e le relative
 *	distanze al quadrato, memorizzandoli in input->nn_id e input->nn_dist.
 *	Le liste sono ordinate per distanza; a parita' vince l'indice minore.
 */
void knngraph(params *input) {
  int n = input->n;          // punti
  int dim = input->dim;      // dimensione
  const int K = K_NEIGHBORS; // numero vicini fissato 8

  const type *dataset = input->dataset;
  int *nn_id = input->nn_id;
  type *nn_dist = input->nn_dist;

  for (int i = 0; i < n; i++) { // interiamo i punti
    int *row_id = &nn_id[i * K];
    type *row_dist = &nn_dist[i * K];

    for (int k = 0; k < K; k++) { // Inizializazzione k Vicini
      row_id[k] = -1;
      row_dist[k] = INFINITY;
    }

    // accedo a dataset il minor numero di volte possibile
    const type *point_i = &dataset[i * dim];
    for (int j = 0; j < n; j++) { // iteriamo gli altri punti

      // Escludo il punto stesso
      if (i == j)
        continue;

      type dist = 0.0f;

      // nuovamente, accedo a dataset il minor numero di volte possibile
      const type *point_j = &dataset[j * dim];
      for (int d = 0; d < dim; d++) {

        type diff = point_i[d] - point_j[d];

        dist += diff * diff;
      }

      for (int k = 0; k < K; k++) {

        if (dist < row_dist[k] || (dist == row_dist[k] && j < row_id[k])) {

          for (int l = K - 1; l > k;
               l--) { // iterazione da destra verso sinistra

            row_id[l] = row_id[l - 1];
            row_dist[l] = row_dist[l - 1];
          }

          row_id[k] = j;
          row_dist[k] = dist;

          break;
        }
      }
    }

    // calcolo la radice quadrata alla fine perché è un'operazione molto
    // onerosa per la cpu e conviene farla il meno possibile
    for (int k = 0; k < K; k++) {
      if (row_id[k] != -1) {
        // meglio usare la versione per float della radice
        row_dist[k] = sqrtf(row_dist[k]);
      }
    }
  }
}

/*
 *	affinity
 *	========
 *
 *	A partire dalle liste dei K vicini costruisce il grafo simmetrico,
 *	le scale locali, la matrice di affinita' W, i gradi e la matrice
 *	normalizzata M, memorizzata in forma sparsa (input->row_ptr,
 *	input->col_idx, input->val, input->nnz).
 */
void affinity(params *input) {

  int N = input->n;
  int K = input->k;

  type *sigma = malloc(N * sizeof(type));
  type *degree = calloc(N, sizeof(type));

  type *W = calloc(N * N, sizeof(type));

  //  Calcolo delle scale locali
  for (int i = 0; i < N; i++) {
    sigma[i] = input->nn_dist[i * K + (K - 1)];
  }

  // calcolo Matrice Affintà
  for (int i = 0; i < N; i++) {

    for (int k = 0; k < K; k++) {

      int j = input->nn_id[i * K + k];

      if (j < 0 || j >= N || j == i)
        continue;

      type dist = input->nn_dist[i * K + k];

      type numeratore = sigma[i] * sigma[j];

      type denominatore = numeratore + (dist * dist);

      type wij = numeratore / denominatore; // calcolo affinità

      W[i * N + j] = wij; // il grafo deve essere simmetrico, deve essereci
                          // collegamneto tra i->j e j->i
      W[j * N + i] = wij;
    }
  }

  // calcolo gradi -> somma degli elementi di ogni riga di W
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < N; j++) {
      degree[i] += W[i * N + j];
    }
  }

  // Elementi non nulli nella matrice
  int nnz = 0; // conta gli elementi non nulli per ogni riga
  input->row_ptr =
      malloc((N + 1) * sizeof(int)); // row_ptr -> salva il numero degli elemnti
                                     // non nulli di ogni riga in una lista
  for (int i = 0; i < N; i++) {

    input->row_ptr[i] =
        nnz; // contiene gli elementi non nulli compreso lo 0, prima iterazione

    for (int j = 0; j < N; j++) {

      if (W[i * N + j] != 0.0) {
        nnz++;
      }
    }
  }
  input->row_ptr[N] = nnz;

  // costruzione della matrice normalizzata
  input->col_idx =
      malloc(nnz * sizeof(int)); // col_idx-> è un array che contiene l'indice
                                 // delle colonne degli elemnti salvati in Val
  input->val = malloc(
      nnz * sizeof(type)); // array che contiene gli elementi normalizzati

  int pos = 0; // serve per scorrere gli array

  for (int i = 0; i < N; i++) {

    for (int j = 0; j < N; j++) {

      if (W[i * N + j] != 0.0) {

        input->val[pos] = W[i * N + j] / sqrt(degree[i] * degree[j]);

        input->col_idx[pos] = j;
        pos++;
      }
    }
  }

  input->nnz = nnz;

  // Liberazione della memoria temporanea
  free(sigma);
  free(degree);
  free(W);
}

void orthonormalize(type *Z, int N, int c) {

  for (int j = 0; j < c; j++) {

    // Rendo la colonna j ortogonale alle precedenti
    for (int l = 0; l < j; l++) {

      // r = z_l · z_j   Prodotto scalare
      type r = 0.0;

      for (int i = 0; i < N; i++) {
        r += Z[i * c + l] * Z[i * c + j];
      }

      // z_j = z_j - r * z_l   sottraggo la sua proiezione
      for (int i = 0; i < N; i++) {
        Z[i * c + j] -= r * Z[i * c + l];
      }
    }

    // Calcolo della norma della colonna j
    type norm = 0.0;

    for (int i = 0; i < N; i++) {
      norm += Z[i * c + j] * Z[i * c + j];
    }

    norm = sqrt(norm);

    // Normalizzazione della colonna j
    if (norm > 1e-12) {
      for (int i = 0; i < N; i++) {
        Z[i * c + j] /= norm;
      }
    }
  }
}

/*
 *	eigenvectors
 *	============
 *
 *	Calcola i c autovettori dominanti di M mediante iterazione
 *	ortogonale (input->eig_iters iterazioni) e li memorizza in input->U
 *	(N x c, row-major, gia' allocata dal chiamante).
 */
void eigenvectors(params *input) {

  int N = input->N;
  int c = input->c;
  int T = input->eig_iters;

  type *U = input->U; // matrice bidimensionale, memorizzata in un array
                      // monodimensionale

  // Inizializzazione deterministica di U
  // U(i,j) = 1 se i % c == j, 0 altrimenti
  for (int i = 0; i < N; i++) {
    for (int j = 0; j < c; j++) {
      U[i * c + j] = (i % c == j) ? 1.0 : 0.0;
    }
  }

  //  Ortonormalizzazione iniziale
  orthonormalize(U, N, c);

  // Matrice temporanea Z
  type *Z = malloc(N * c * sizeof(type));

  // 3. Iterazione ortogonale
  for (int t = 0; t < T; t++) {

    // Z = 1/2 * (U + M*U)   per trovare i autovettori con gli autovalori piu
    // grandi, M= matrice affinità
    for (int i = 0; i < N; i++) {
      for (int j = 0; j < c; j++) {

        type sum = 0.0;

        // Prodotto M*U utilizzando il formato CSR
        for (int p = input->row_ptr[i]; p < input->row_ptr[i + 1]; p++) {

          int col = input->col_idx[p];

          sum += input->val[p] * U[col * c + j];
        }

        Z[i * c + j] = 0.5 * (U[i * c + j] + sum);
      }
    }

    //  Ortonormalizzazione di Z
    orthonormalize(Z, N, c);

    //  Aggiornamento U = Z, ora U conterrà gli autovettori dominanti
    for (int i = 0; i < N * c; i++) {
      U[i] = Z[i];
    }
  }

  free(Z);
}

/*
 *	normalize
 *	=========
 *
 *	Normalizza ogni riga di input->U in modo che abbia norma unitaria,
 *	ottenendo (in place) la matrice Y. Una riga nulla resta nulla.
 */
void normalize(params *input) {

  int righe = input->N;
  int cols = input->c;

  type *U = input->U;

  for (int i = 0; i < righe; i++) {

    type norm = 0.0;

    for (int j = 0; j < cols; j++) {

      norm +=
          U[i * cols + j] *
          U[i * cols + j]; // U creato secondo la row major, calcolo cosi ||ui||
    }

    norm = sqrt(norm);

    if (norm > 0.0) {

      for (int j = 0; j < cols; j++) {

        U[i * cols + j] /= norm;
      }
    }
  }
}

/*
 *	spectral
 *	========
 *
 *	Calcola la matrice Y, ossia la matrice U dei c autovettori dominanti
 *	della matrice di affinita' normalizzata del grafo dei K vicini,
 *	con le righe normalizzate a norma unitaria.
 *	Il clustering delle righe di Y (k-means) e' eseguito in Python.
 *
 *	input->U deve essere allocata dal chiamante (N x c elementi);
 *	al termine contiene Y.
 *	Le strutture intermedie allocate qui vanno liberate con spectral_free.
 */
void spectral(params *input) {
  knngraph(input);
  affinity(input);
  eigenvectors(input);
  normalize(input);
}

/*
 *	spectral_free
 *	=============
 *
 *	Libera eventuali strutture intermedie
 */
void spectral_free(params *input) {

  free(input->nn_id);
  free(input->nn_dist);

  free(input->row_ptr);
  free(input->col_idx);
  free(input->val);

  input->nn_id = NULL;
  input->nn_dist = NULL;

  input->row_ptr = NULL;
  input->col_idx = NULL;
  input->val = NULL;

  input->nnz = 0;
}
