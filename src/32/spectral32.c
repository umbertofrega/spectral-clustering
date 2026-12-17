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
  int n = input->N;          // punti
  int dim = input->D;        // dimensione
  const int K = K_NEIGHBORS; // numero vicini fissato 8

  const type *dataset = input->DS;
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
  const int n = input->N;
  const int K = K_NEIGHBORS;
  const int *nn_id = input->nn_id;
  const type *nn_dist = input->nn_dist;

  /*
   * Calcolo delle scale locali, per ogni punto i, sigma[i] è la distanza euclidea dal suo K-esimo vicino.
   * Poiché nn_dist memorizza le distanze al quadrato, applichiamo sqrtf().
   */
  type *sigma = malloc(n * sizeof(type)); //elenco di distanze con il più lontano di 8 vicini
  for (int i = 0; i < n; i++) {
    sigma[i] = sqrtf(nn_dist[i * K + (K - 1)]);
  }

  /*
   * Raccolta degli archi diretti e simmetrici (formato COO con 3 array), per ogni coppia (i, j) 
   * calcolata nel K-NN ci calcoliamo il peso w_ij e
   * inseriamo sia l'arco (i -> j) che l'arco inverso (j -> i) per rendere il
   * grafo non orientato. Nel frattempo contiamo gli archi per riga.
   */
  int max_edges = 2 * n * K;
  int *row_counts = calloc(n, sizeof(int));
  int *edge_u = malloc(max_edges * sizeof(int));
  int *edge_v = malloc(max_edges * sizeof(int));
  type *edge_w = malloc(max_edges * sizeof(type));
  int e_count = 0;

  for (int i = 0; i < n; i++) {
    const int *row_id = &nn_id[i * K];
    const type *row_dist = &nn_dist[i * K];

    for (int k = 0; k < K; k++) {
      int j = row_id[k];
      if (j < 0 || j >= n || j == i)
        continue;

      type dist_sq = row_dist[k];
      type num = sigma[i] * sigma[j];
      type wij = num / (num + dist_sq);

      // Arco diretto (i -> j)
      edge_u[e_count] = i;
      edge_v[e_count] = j;
      edge_w[e_count] = wij;
      e_count++;
      row_counts[i]++;

      // Arco simmetrico (j -> i)
      edge_u[e_count] = j;
      edge_v[e_count] = i;
      edge_w[e_count] = wij;
      e_count++;
      row_counts[j]++;
    }
  }
  free(sigma);

  /*
   * Raggruppamento degli archi per riga tramite Counting Sort
   * Calcoliamo le posizioni di inizio di ciascuna riga (bucket_start) come somma
   * prefissa di row_counts, poi spostiamo gli archi in sorted_v e sorted_w in
   * modo che tutti i vicini dello stesso nodo siano contigui in memoria.
   */
  int *bucket_start = malloc((n + 1) * sizeof(int));
  bucket_start[0] = 0;
  for (int i = 0; i < n; i++) {
    bucket_start[i + 1] = bucket_start[i] + row_counts[i];
  }

  int *cursor = malloc(n * sizeof(int));
  for (int i = 0; i < n; i++) {
    cursor[i] = bucket_start[i];
  }

  int *sorted_v = malloc(e_count * sizeof(int));
  type *sorted_w = malloc(e_count * sizeof(type));

  for (int e = 0; e < e_count; e++) {
    int u = edge_u[e];
    int pos = cursor[u]++;
    sorted_v[pos] = edge_v[e];
    sorted_w[pos] = edge_w[e];
  }

  free(edge_u);
  free(edge_v);
  free(edge_w);
  free(cursor);
  free(row_counts);

  /*
   * Calcolo dei gradi e costruzione CSR
   * Un arco (i -> j) può comparire due volte nello stesso bucket se j era nei
   * vicini di i e viceversa. L'array marker memorizza l'ultima riga in cui un
   * vicino v è stato inserito: se marker[v] != i, l'arco è nuovo e lo salviamo
   * nella matrice CSR accumulando il peso nel grado del nodo i (Eq. 5).
   */
  int *row_ptr = malloc((n + 1) * sizeof(int));
  int *col_idx = malloc(e_count * sizeof(int));
  type *val = malloc(e_count * sizeof(type));
  type *degree = calloc(n, sizeof(type));

  int *marker = malloc(n * sizeof(int));
  for (int i = 0; i < n; i++) {
    marker[i] = -1;
  }

  int nnz = 0;
  for (int i = 0; i < n; i++) {
    row_ptr[i] = nnz;
    int start = bucket_start[i];
    int end = bucket_start[i + 1];

    for (int p = start; p < end; p++) {
      int v = sorted_v[p];
      if (marker[v] != i) {
        marker[v] = i;
        type w = sorted_w[p];

        col_idx[nnz] = v;
        val[nnz] = w;
        degree[i] += w;
        nnz++;
      }
    }
  }
  row_ptr[n] = nnz;

  free(marker);
  free(bucket_start);
  free(sorted_v);
  free(sorted_w);

  /*
   * 5. Normalizzazione della matrice di affinità.
   * Precalcoliamo 1 / sqrt(degree[i]) una volta per nodo per sostituire
   * radice quadrata e divisione con semplici moltiplicazioni nel ciclo CSR.
   */
  type *inv_sqrt_deg = malloc(n * sizeof(type));
  for (int i = 0; i < n; i++) {
    inv_sqrt_deg[i] = 1.0f / sqrtf(degree[i]);
  }
  free(degree);

  for (int i = 0; i < n; i++) {
    type scale_i = inv_sqrt_deg[i];
    for (int p = row_ptr[i]; p < row_ptr[i + 1]; p++) {
      val[p] *= scale_i * inv_sqrt_deg[col_idx[p]];
    }
  }
  free(inv_sqrt_deg);

  
  
  //Salvataggio dei risultati nella struct params
  input->row_ptr = row_ptr;
  input->col_idx = col_idx;
  input->val = val;
  input->nnz = nnz;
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
  const int n = input->N;
  input->nn_id = malloc(n * K_NEIGHBORS * sizeof(int));
  input->nn_dist = malloc(n * K_NEIGHBORS * sizeof(type));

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
