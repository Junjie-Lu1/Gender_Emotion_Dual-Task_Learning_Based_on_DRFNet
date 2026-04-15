import numpy as np
import os
import matplotlib.pyplot as plt
from glob import glob
from sklearn.manifold import TSNE
from sklearn.decomposition import PCA


VISUALIZATION_METHOD = 'UMAP'
PERPLEXITY = 30
N_ITER = 1000
OUTPUT_DIR = 'graph'


def load_features_from_folder(folder_path):
    features_dir = os.path.join(folder_path, "features")
    
    if not os.path.exists(features_dir):
        print(f"  Warning: features directory not found: {features_dir}")
        return None, None
    
    feature_files = sorted(glob(os.path.join(features_dir, "features_test_subject_*.npy")))
    
    if not feature_files:
        print(f"  Warning: no feature files found in {features_dir}")
        return None, None
    
    all_features = []
    for f in feature_files:
        features = np.load(f)
        all_features.append(features)
    
    all_features = np.concatenate(all_features, axis=0)
    print(f"  Loaded {len(feature_files)} files, total samples: {all_features.shape[0]}, feature dim: {all_features.shape[1]}")
    
    return all_features, feature_files


def apply_tsne(features, perplexity=30, n_iter=1000):
    print(f"  Running t-SNE with perplexity={perplexity}, n_iter={n_iter}...")
    tsne = TSNE(n_components=2, perplexity=perplexity, n_iter=n_iter, random_state=42)
    features_2d = tsne.fit_transform(features)
    return features_2d


def apply_umap(features, n_neighbors=15, min_dist=0.1):
    try:
        import umap
        print(f"  Running UMAP with n_neighbors={n_neighbors}, min_dist={min_dist}...")
        reducer = umap.UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
        features_2d = reducer.fit_transform(features)
        return features_2d
    except ImportError:
        print("  Error: umap-learn not installed. Please install with: pip install umap-learn")
        return None


def apply_pca(features, n_components=50):
    print(f"  Running PCA to reduce to {n_components} dimensions...")
    pca = PCA(n_components=n_components, random_state=42)
    features_reduced = pca.fit_transform(features)
    print(f"  PCA explained variance ratio: {sum(pca.explained_variance_ratio_):.4f}")
    return features_reduced


def visualize_features(features, method_name, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    
    print(f"\n  Processing {method_name}...")
    
    features_reduced = apply_pca(features, n_components=50)
    
    if VISUALIZATION_METHOD == 't-SNE':
        features_2d = apply_tsne(features_reduced, perplexity=PERPLEXITY, n_iter=N_ITER)
    elif VISUALIZATION_METHOD == 'UMAP':
        features_2d = apply_umap(features_reduced)
    else:
        print(f"  Error: unknown visualization method: {VISUALIZATION_METHOD}")
        return
    
    plt.figure(figsize=(12, 10))
    plt.scatter(features_2d[:, 0], features_2d[:, 1], alpha=0.5, s=10)
    plt.title(f'{method_name}\n{VISUALIZATION_METHOD} Visualization (n={features.shape[0]})')
    plt.xlabel(f'{VISUALIZATION_METHOD} Dimension 1')
    plt.ylabel(f'{VISUALIZATION_METHOD} Dimension 2')
    plt.grid(True, alpha=0.3)
    
    safe_name = method_name.replace('/', '_').replace('\\', '_')
    output_file = os.path.join(output_dir, f'{safe_name}_{VISUALIZATION_METHOD}.png')
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"  Saved: {output_file}")
    return output_file


def main():
    print(f"Using visualization method: {VISUALIZATION_METHOD}")
    if VISUALIZATION_METHOD == 't-SNE':
        print(f"t-SNE parameters: perplexity={PERPLEXITY}, n_iter={N_ITER}")
    print()
    
    base_dir = '.'
    output_dir = OUTPUT_DIR
    
    method_folders = sorted(glob(os.path.join(base_dir, "Pro_log_cross_subject*")))
    
    print(f"Found {len(method_folders)} method folders")
    
    results = {}
    
    for folder in method_folders:
        folder_name = os.path.basename(folder)
        
        print(f"\n{'='*60}")
        print(f"Processing: {folder_name}")
        print('='*60)
        
        features, _ = load_features_from_folder(folder)
        
        if features is None:
            print(f"  Skipping {folder_name} - no features found")
            continue
        
        output_file = visualize_features(features, folder_name, output_dir)
        results[folder_name] = output_file
    
    print(f"\n{'='*60}")
    print("Visualization Complete!")
    print('='*60)
    print(f"\nAll results saved to: {output_dir}")
    print("\nGenerated files:")
    for method, filepath in results.items():
        print(f"  - {os.path.basename(filepath)}")


if __name__ == "__main__":
    main()
