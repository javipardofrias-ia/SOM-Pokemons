# SOM-Pokemons

### 📘 Description

This Jupyter notebook (`LAB01_Ejer2_Def (3).ipynb`) implements a **Self-Organizing Map (SOM)** — a type of unsupervised artificial neural network — designed to cluster and visualize high-dimensional color data. The goal of this exercise is to explore the capability of SOMs to detect and organize structure in data without labeled supervision.

The project includes environment setup, dataset preprocessing, dimensionality reduction, and full training of the SOM model. It emphasizes visualization using both 2D and 3D projections, enabling an intuitive understanding of how similar data points are organized within the map's topology.

### 🛠️ Requirements

This project uses Python and the following scientific and machine learning libraries:

* `numpy` – for numerical computations and array manipulation.
* `pandas` – for data loading, cleaning, and transformation.
* `re` – regular expressions, although not central to this implementation.
* `matplotlib.pyplot` and `matplotlib.patches` – for 2D and 3D visualizations.
* `mpl_toolkits.mplot3d` – for plotting data in 3D space.
* `sklearn.preprocessing`:

  * `StandardScaler` and `MinMaxScaler` for feature scaling,
  * `OneHotEncoder` and `LabelEncoder` for handling categorical data.
* `sklearn.decomposition.PCA` – for reducing high-dimensional input data to principal components for both preprocessing and initialization of SOM weights.

> To install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn
```

---

### 📂 Dataset

The model is trained on a custom dataset named `pokemon_train.csv`. This dataset is assumed to contain numerical features (e.g., color strengths, type effectiveness, etc.) and some categorical columns.

**Preprocessing steps include:**

* Dropping non-numerical or irrelevant columns: `id`, `name`, `type1`, and `type2`.
* Normalizing numeric columns (especially those starting with `against_`) using `MinMaxScaler` to bring the values into the \[0, 1] range.
* (Optional) Applying One-Hot Encoding to categorical features, though this part is partially implemented and commented out in the current version.

This preprocessing ensures the input data is well-conditioned for SOM training, where distance metrics like Euclidean distance are sensitive to feature scaling.

---

### 🧠 SOM Network Configuration

The SOM model is implemented from scratch using NumPy and custom logic. Its configuration includes the following parameters:

| Hyperparameter       | Description                                                              | Value    |
| -------------------- | ------------------------------------------------------------------------ | -------- |
| `lado_mapa`          | Size of the Kohonen map (width and height)                               | `40`     |
| `periodo`            | Number of training iterations (epochs)                                   | `10,000` |
| `learning_rate`      | Initial learning rate for weight updates                                 | `0.05`   |
| `vecindario_inicial` | Initial radius of the neighborhood function (set as half of `lado_mapa`) | `20`     |
| `normalizar_datos`   | Boolean flag to determine whether the input is normalized                | `True`   |

Each neuron in the 2D grid learns to represent a particular region of the input space. Over time, nearby neurons in the grid organize themselves to represent similar features from the dataset, creating a topology-preserving map.

---

### 🧬 Weight Initialization using PCA

The SOM uses an advanced initialization method via Principal Component Analysis (PCA), which improves convergence and provides a more structured map from the start.

#### Function: `initialize_weights_with_pca(data, lado_mapa)`

This method:

* Computes the two principal components (PC1 and PC2) of the input data.
* Projects a grid of `(lado_mapa x lado_mapa)` points along the directions of PC1 and PC2.
* Initializes each neuron's weight vector near the mean of the data, in the subspace defined by the PCA components.

This form of initialization provides a head start to the SOM by aligning the initial weights with the dominant patterns in the data, reducing training time and often resulting in more meaningful organization of clusters.

---

### 📈 Training Process Overview

The SOM is trained over a fixed number of iterations (`periodo`). In each iteration:

1. A random input vector is selected.
2. The **Best Matching Unit (BMU)** — the neuron whose weights are closest to the input — is identified using Euclidean distance.
3. A **neighborhood function** (usually Gaussian) is applied to determine how much each surrounding neuron should update its weights.
4. Weights of neurons within the neighborhood are updated to move closer to the input vector.
5. The neighborhood radius and learning rate decay over time to allow fine-tuning as the training progresses.

This process allows the map to form clusters where nearby neurons respond to similar inputs, creating a topologically coherent representation of the dataset.

---

### 📊 Visualizations

The notebook includes a variety of plots to:

* Show how the SOM organizes clusters.
* Compare the original and mapped data in both 2D and 3D.
* Inspect how neurons evolve over time and which areas of the map are more active.

---

### 📌 Use Cases and Applications

Self-Organizing Maps are widely used in:

* Color space visualization.
* Dimensionality reduction for exploratory data analysis.
* Clustering and anomaly detection.
* Feature extraction in unsupervised learning pipelines.



