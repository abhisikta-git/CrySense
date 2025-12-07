import numpy as np
import pandas as pd
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt

from train import train_model
from config import SAMPLE_RATE, CLEAN_AUDIO_DIR, AUGMENTED_AUDIO_DIR

# Configuration
OUTPUT_DIR = Path("outputs/benchmarks")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

FEATURE_TYPES = ['mfcc', 'mel', 'mfcc_mel', 'hybrid']


def benchmark_single_directory(audio_dir, dir_label, use_kfold=False):
    """
    Train models with all feature types for a single directory
    
    Args:
        audio_dir: Path to audio directory
        dir_label: Label for this directory (e.g., 'clean', 'augmented')
        use_kfold: Whether to use k-fold cross validation
    
    Returns:
        List of result dictionaries
    """
    results = []
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    print("="*70)
    print(f"BENCHMARK: {dir_label.upper()} AUDIO")
    print("="*70)
    print(f"Directory: {audio_dir}")
    print(f"Sample Rate: {SAMPLE_RATE} Hz")
    print(f"K-Fold: {use_kfold}")
    print(f"Feature Types: {FEATURE_TYPES}")
    print("="*70)
    
    for feature_type in FEATURE_TYPES:
        print(f"\n{'='*70}")
        print(f"Training with feature type: {feature_type.upper()}")
        print(f"{'='*70}\n")
        
        try:
            # Train model with unique suffix for directory and feature type
            save_suffix = f"_{dir_label}_{feature_type}"
            
            model, label_encoder, metrics = train_model(
                audio_dir, 
                use_kfold=use_kfold, 
                feature_type=feature_type,
                save_suffix=save_suffix
            )
            
            if model is None:
                print(f"❌ Failed to train {feature_type}")
                continue
            
            # Store results
            result = {
                'directory': dir_label,
                'feature_type': feature_type,
                'test_accuracy': metrics['test_accuracy'],
                'test_loss': metrics['test_loss'],
                'train_accuracy': metrics.get('train_accuracy', None),
                'train_loss': metrics.get('train_loss', None),
                'num_features': metrics['num_features'],
                'model_path': f"baby_cry_model{save_suffix}.keras",
                'training_time': metrics.get('training_time', None),
                'epochs_trained': metrics.get('epochs_trained', None)
            }
            
            if use_kfold:
                result['kfold_mean'] = metrics.get('kfold_mean', None)
                result['kfold_std'] = metrics.get('kfold_std', None)
            
            results.append(result)
            
            print(f"\n✓ {feature_type.upper()} completed:")
            print(f"  Test Accuracy: {metrics['test_accuracy']:.4f}")
            print(f"  Test Loss: {metrics['test_loss']:.4f}")
            print(f"  Features: {metrics['num_features']}")
            
        except Exception as e:
            print(f"❌ Error training {feature_type}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    return results, timestamp


def generate_directory_report(results, dir_label, timestamp, use_kfold):
    """Generate report for a single directory"""
    
    if not results:
        print(f"\n❌ No results to report for {dir_label}")
        return None
    
    df = pd.DataFrame(results)
    df = df.sort_values('test_accuracy', ascending=False)
    
    # Print summary table
    print(f"\n{'='*70}")
    print(f"RESULTS SUMMARY - {dir_label.upper()}")
    print(f"{'='*70}\n")
    print(df.to_string(index=False))
    
    # Find best model
    best = df.iloc[0]
    print(f"\n{'='*70}")
    print(f"🏆 BEST MODEL ({dir_label.upper()}): {best['feature_type'].upper()}")
    print(f"{'='*70}")
    print(f"  Accuracy: {best['test_accuracy']:.4f}")
    print(f"  Loss: {best['test_loss']:.4f}")
    print(f"  Features: {best['num_features']}")
    print(f"  Model: {best['model_path']}")
    print(f"{'='*70}")
    
    # Save individual directory results
    dir_output = OUTPUT_DIR / dir_label
    dir_output.mkdir(exist_ok=True)
    
    # JSON
    json_path = dir_output / f"benchmark_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)
    
    # CSV
    csv_path = dir_output / f"benchmark_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    
    # Text report
    txt_path = dir_output / f"benchmark_{timestamp}.txt"
    with open(txt_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write(f"BENCHMARK RESULTS - {dir_label.upper()}\n")
        f.write("="*70 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Sample Rate: {SAMPLE_RATE} Hz\n")
        f.write(f"K-Fold: {use_kfold}\n\n")
        f.write("="*70 + "\n")
        f.write("RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\n" + "="*70 + "\n")
        f.write(f"BEST MODEL: {best['feature_type'].upper()}\n")
        f.write("="*70 + "\n")
        f.write(f"Accuracy: {best['test_accuracy']:.4f}\n")
        f.write(f"Loss: {best['test_loss']:.4f}\n")
        f.write(f"Features: {best['num_features']}\n")
        f.write(f"Model: {best['model_path']}\n")
    
    # Generate plots for this directory
    plot_path = dir_output / f"benchmark_{timestamp}.png"
    generate_single_directory_plots(df, dir_label, plot_path)
    
    print(f"\n✓ {dir_label.upper()} results saved to: {dir_output}")
    
    return df


def generate_single_directory_plots(df, dir_label, plot_path):
    """Generate visualization for a single directory"""
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f'Benchmark Results - {dir_label.upper()}', fontsize=16, fontweight='bold')
    
    # 1. Test Accuracy Comparison
    axes[0, 0].bar(df['feature_type'], df['test_accuracy'], color='steelblue')
    axes[0, 0].set_title('Test Accuracy by Feature Type', fontsize=12, fontweight='bold')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].set_ylim(0, 1)
    axes[0, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['test_accuracy']):
        axes[0, 0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    
    # 2. Test Loss Comparison
    axes[0, 1].bar(df['feature_type'], df['test_loss'], color='coral')
    axes[0, 1].set_title('Test Loss by Feature Type', fontsize=12, fontweight='bold')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['test_loss']):
        axes[0, 1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    
    # 3. Number of Features
    axes[1, 0].bar(df['feature_type'], df['num_features'], color='lightgreen')
    axes[1, 0].set_title('Feature Dimensions', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Number of Features')
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, v in enumerate(df['num_features']):
        axes[1, 0].text(i, v + 1, str(int(v)), ha='center', fontweight='bold')
    
    # 4. Accuracy vs Features Scatter
    axes[1, 1].scatter(df['num_features'], df['test_accuracy'], s=200, c='purple', alpha=0.6)
    for i, txt in enumerate(df['feature_type']):
        axes[1, 1].annotate(txt, (df['num_features'].iloc[i], df['test_accuracy'].iloc[i]),
                           xytext=(5, 5), textcoords='offset points')
    axes[1, 1].set_title('Accuracy vs Feature Dimensions', fontsize=12, fontweight='bold')
    axes[1, 1].set_xlabel('Number of Features')
    axes[1, 1].set_ylabel('Test Accuracy')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()


def generate_combined_report(all_results, timestamp, use_kfold):
    """Generate combined comparison report across directories"""
    
    if not all_results:
        print("\n❌ No results to compare")
        return
    
    df = pd.DataFrame(all_results)
    
    print(f"\n{'='*70}")
    print("COMBINED COMPARISON - ALL DIRECTORIES")
    print(f"{'='*70}\n")
    print(df.to_string(index=False))
    
    # Save combined results
    combined_dir = OUTPUT_DIR / "combined"
    combined_dir.mkdir(exist_ok=True)
    
    # JSON
    json_path = combined_dir / f"benchmark_combined_{timestamp}.json"
    with open(json_path, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    # CSV
    csv_path = combined_dir / f"benchmark_combined_{timestamp}.csv"
    df.to_csv(csv_path, index=False)
    
    # Text report
    txt_path = combined_dir / f"benchmark_combined_{timestamp}.txt"
    with open(txt_path, 'w') as f:
        f.write("="*70 + "\n")
        f.write("COMBINED BENCHMARK COMPARISON\n")
        f.write("="*70 + "\n\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"Sample Rate: {SAMPLE_RATE} Hz\n")
        f.write(f"K-Fold: {use_kfold}\n\n")
        f.write("="*70 + "\n")
        f.write("ALL RESULTS\n")
        f.write("="*70 + "\n\n")
        f.write(df.to_string(index=False))
        f.write("\n\n")
        
        # Best per directory
        for dir_label in df['directory'].unique():
            dir_df = df[df['directory'] == dir_label].sort_values('test_accuracy', ascending=False)
            best = dir_df.iloc[0]
            f.write("="*70 + "\n")
            f.write(f"BEST FOR {dir_label.upper()}: {best['feature_type'].upper()}\n")
            f.write("="*70 + "\n")
            f.write(f"Accuracy: {best['test_accuracy']:.4f}\n")
            f.write(f"Loss: {best['test_loss']:.4f}\n")
            f.write(f"Features: {best['num_features']}\n\n")
        
        # Overall best
        overall_best = df.sort_values('test_accuracy', ascending=False).iloc[0]
        f.write("="*70 + "\n")
        f.write(f"🏆 OVERALL BEST: {overall_best['directory'].upper()} - {overall_best['feature_type'].upper()}\n")
        f.write("="*70 + "\n")
        f.write(f"Accuracy: {overall_best['test_accuracy']:.4f}\n")
        f.write(f"Loss: {overall_best['test_loss']:.4f}\n")
        f.write(f"Features: {overall_best['num_features']}\n")
        f.write(f"Model: {overall_best['model_path']}\n")
    
    # Generate combined comparison plots
    plot_path = combined_dir / f"benchmark_combined_{timestamp}.png"
    generate_combined_plots(df, plot_path)
    
    print(f"\n✓ Combined results saved to: {combined_dir}")
    
    # Print overall winner
    print(f"\n{'='*70}")
    print(f"🏆 OVERALL BEST MODEL")
    print(f"{'='*70}")
    print(f"  Directory: {overall_best['directory'].upper()}")
    print(f"  Feature: {overall_best['feature_type'].upper()}")
    print(f"  Accuracy: {overall_best['test_accuracy']:.4f}")
    print(f"  Loss: {overall_best['test_loss']:.4f}")
    print(f"  Model: {overall_best['model_path']}")
    print(f"{'='*70}")


def generate_combined_plots(df, plot_path):
    """Generate combined comparison visualization"""
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    fig.suptitle('Combined Benchmark Comparison', fontsize=16, fontweight='bold')
    
    directories = df['directory'].unique()
    colors = ['steelblue', 'coral', 'lightgreen', 'purple']
    dir_colors = {dir_label: colors[i % len(colors)] for i, dir_label in enumerate(directories)}
    
    # 1. Accuracy Comparison - Grouped Bar Chart
    feature_types = df['feature_type'].unique()
    x = np.arange(len(feature_types))
    width = 0.8 / len(directories)
    
    for i, dir_label in enumerate(directories):
        dir_df = df[df['directory'] == dir_label].set_index('feature_type')
        accuracies = [dir_df.loc[ft, 'test_accuracy'] if ft in dir_df.index else 0 for ft in feature_types]
        offset = (i - len(directories)/2 + 0.5) * width
        bars = axes[0, 0].bar(x + offset, accuracies, width, label=dir_label, color=dir_colors[dir_label])
        
        # Add value labels on top of bars
        for j, (bar, acc) in enumerate(zip(bars, accuracies)):
            if acc > 0:
                axes[0, 0].text(bar.get_x() + bar.get_width()/2, acc + 0.01, 
                               f'{acc:.3f}', ha='center', va='bottom', fontsize=8)
    
    axes[0, 0].set_xlabel('Feature Type')
    axes[0, 0].set_ylabel('Test Accuracy')
    axes[0, 0].set_title('Test Accuracy Comparison', fontsize=12, fontweight='bold')
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels(feature_types)
    axes[0, 0].legend()
    axes[0, 0].grid(axis='y', alpha=0.3)
    axes[0, 0].set_ylim(0, 1)
    
    # 2. Loss Comparison - Grouped Bar Chart
    for i, dir_label in enumerate(directories):
        dir_df = df[df['directory'] == dir_label].set_index('feature_type')
        losses = [dir_df.loc[ft, 'test_loss'] if ft in dir_df.index else 0 for ft in feature_types]
        offset = (i - len(directories)/2 + 0.5) * width
        bars = axes[0, 1].bar(x + offset, losses, width, label=dir_label, color=dir_colors[dir_label])
        
        # Add value labels on top of bars
        for j, (bar, loss) in enumerate(zip(bars, losses)):
            if loss > 0:
                axes[0, 1].text(bar.get_x() + bar.get_width()/2, loss + 0.01, 
                               f'{loss:.3f}', ha='center', va='bottom', fontsize=8)
    
    axes[0, 1].set_xlabel('Feature Type')
    axes[0, 1].set_ylabel('Test Loss')
    axes[0, 1].set_title('Test Loss Comparison', fontsize=12, fontweight='bold')
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels(feature_types)
    axes[0, 1].legend()
    axes[0, 1].grid(axis='y', alpha=0.3)
    
    # 3. Best Model per Directory
    best_per_dir = df.loc[df.groupby('directory')['test_accuracy'].idxmax()]
    axes[1, 0].bar(best_per_dir['directory'], best_per_dir['test_accuracy'], 
                   color=[dir_colors[d] for d in best_per_dir['directory']])
    axes[1, 0].set_title('Best Accuracy per Directory', fontsize=12, fontweight='bold')
    axes[1, 0].set_ylabel('Test Accuracy')
    axes[1, 0].set_ylim(0, 1)
    axes[1, 0].grid(axis='y', alpha=0.3)
    for i, (dir_label, acc, ft) in enumerate(zip(best_per_dir['directory'], 
                                                   best_per_dir['test_accuracy'],
                                                   best_per_dir['feature_type'])):
        axes[1, 0].text(i, acc + 0.02, f'{acc:.4f}\n({ft})', ha='center', fontweight='bold')
    
    # 4. Scatter: Accuracy vs Features (colored by directory)
    for dir_label in directories:
        dir_df = df[df['directory'] == dir_label]
        axes[1, 1].scatter(dir_df['num_features'], dir_df['test_accuracy'], 
                          s=200, label=dir_label, color=dir_colors[dir_label], alpha=0.6)
        for _, row in dir_df.iterrows():
            axes[1, 1].annotate(row['feature_type'], 
                               (row['num_features'], row['test_accuracy']),
                               xytext=(5, 5), textcoords='offset points', fontsize=8)
    
    axes[1, 1].set_xlabel('Number of Features')
    axes[1, 1].set_ylabel('Test Accuracy')
    axes[1, 1].set_title('Accuracy vs Features', fontsize=12, fontweight='bold')
    axes[1, 1].legend(loc='lower right')
    axes[1, 1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(plot_path, dpi=300, bbox_inches='tight')
    plt.close()


def benchmark_all_directories(use_kfold=False):
    """
    Run benchmarks on both clean and augmented directories
    """
    all_results = []
    
    directories = [
        (CLEAN_AUDIO_DIR, 'clean'),
        (AUGMENTED_AUDIO_DIR, 'augmented')
    ]
    
    print("\n" + "="*70)
    print("STARTING COMPREHENSIVE BENCHMARK")
    print("="*70)
    print(f"Directories to benchmark: {len(directories)}")
    print(f"Feature types per directory: {len(FEATURE_TYPES)}")
    print(f"Total models to train: {len(directories) * len(FEATURE_TYPES)}")
    print("="*70 + "\n")
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    for audio_dir, dir_label in directories:
        print(f"\n{'#'*70}")
        print(f"# PROCESSING: {dir_label.upper()}")
        print(f"{'#'*70}\n")
        
        # Run benchmark for this directory
        results, _ = benchmark_single_directory(audio_dir, dir_label, use_kfold)
        
        # Generate individual report
        generate_directory_report(results, dir_label, timestamp, use_kfold)
        
        # Add to combined results
        all_results.extend(results)
    
    # Generate combined comparison report
    if all_results:
        generate_combined_report(all_results, timestamp, use_kfold)
    
    print(f"\n{'='*70}")
    print("✓ ALL BENCHMARKS COMPLETE!")
    print(f"{'='*70}")
    print(f"Total models trained: {len(all_results)}")
    print(f"Results saved in: {OUTPUT_DIR}")
    print(f"  - Individual reports: {OUTPUT_DIR}/clean/ and {OUTPUT_DIR}/augmented/")
    print(f"  - Combined report: {OUTPUT_DIR}/combined/")
    print(f"{'='*70}\n")
    
    return all_results


if __name__ == "__main__":
    import sys
    
    use_kfold = '--kfold' in sys.argv
    
    # Run benchmarks on all directories
    results = benchmark_all_directories(use_kfold=use_kfold)