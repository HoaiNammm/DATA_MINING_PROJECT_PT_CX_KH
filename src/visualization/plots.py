import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix
from wordcloud import WordCloud
import logging
from typing import Dict, Optional, Tuple

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


class ClassificationVisualizer:
    """Visualize classification results."""
    
    @staticmethod
    def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray,
                              labels: Optional[list] = None, figsize: Tuple = (8, 6)) -> plt.Figure:
        """Plot confusion matrix."""
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=figsize)
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                    xticklabels=labels, yticklabels=labels)
        ax.set_title('Confusion Matrix')
        ax.set_ylabel('True Label')
        ax.set_xlabel('Predicted Label')
        
        return fig
    
    @staticmethod
    def plot_model_comparison(results_dict: Dict, metric: str = 'f1_macro',
                              figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot comparison of multiple models."""
        models = list(results_dict.keys())
        scores = [results_dict[m][metric] for m in models]
        
        fig, ax = plt.subplots(figsize=figsize)
        colors = plt.cm.viridis(np.linspace(0, 1, len(models)))
        ax.bar(models, scores, color=colors)
        ax.set_ylabel(metric.upper())
        ax.set_title(f'Model Comparison - {metric.upper()}')
        ax.set_ylim([0, 1])
        
        for i, v in enumerate(scores):
            ax.text(i, v + 0.02, f'{v:.3f}', ha='center')
        
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def plot_error_distribution(error_lengths: list, figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot distribution of error text lengths."""
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.hist(error_lengths, bins=30, edgecolor='black', alpha=0.7)
        ax.set_xlabel('Text Length (words)')
        ax.set_ylabel('Frequency')
        ax.set_title('Distribution of Misclassified Review Lengths')
        ax.axvline(np.mean(error_lengths), color='red', linestyle='--', label=f'Mean: {np.mean(error_lengths):.1f}')
        ax.legend()
        
        plt.tight_layout()
        
        return fig


class ClusteringVisualizer:
    """Visualize clustering results."""
    
    @staticmethod
    def plot_silhouette_scores(silhouette_values: np.ndarray, labels: np.ndarray,
                               figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot silhouette scores."""
        fig, ax = plt.subplots(figsize=figsize)
        
        y_lower = 10
        for i in set(labels):
            if i == -1:  # Skip noise
                continue
            
            cluster_silhouette_values = silhouette_values[labels == i]
            cluster_silhouette_values.sort()
            
            size_cluster_i = cluster_silhouette_values.shape[0]
            y_upper = y_lower + size_cluster_i
            
            ax.fill_betweenx(np.arange(y_lower, y_upper),
                            0, cluster_silhouette_values,
                            alpha=0.7, label=f'Cluster {i}')
            
            y_lower = y_upper + 10
        
        avg_score = np.mean(silhouette_values)
        ax.axvline(x=avg_score, color='red', linestyle='--', label=f'Average: {avg_score:.2f}')
        
        ax.set_xlabel('Silhouette Coefficient')
        ax.set_ylabel('Cluster')
        ax.set_title('Silhouette Plot for K-Means Clusters')
        ax.legend()
        
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def plot_cluster_sizes(cluster_sizes: Dict, figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot cluster sizes."""
        fig, ax = plt.subplots(figsize=figsize)
        
        clusters = list(cluster_sizes.keys())
        sizes = list(cluster_sizes.values())
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(clusters)))
        wedges, texts, autotexts = ax.pie(sizes, labels=clusters, autopct='%1.1f%%',
                                           colors=colors, startangle=90)
        
        ax.set_title('Cluster Distribution')
        
        return fig


class RegressionVisualizer:
    """Visualize regression results."""
    
    @staticmethod
    def plot_predictions_vs_actual(y_true: np.ndarray, y_pred: np.ndarray,
                                   figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot predicted vs actual values."""
        fig, ax = plt.subplots(figsize=figsize)
        
        # Scatter plot
        ax.scatter(y_true, y_pred, alpha=0.6, s=50)
        
        # Perfect prediction line
        min_val = min(y_true.min(), y_pred.min())
        max_val = max(y_true.max(), y_pred.max())
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', lw=2, label='Perfect Prediction')
        
        ax.set_xlabel('Actual Rating')
        ax.set_ylabel('Predicted Rating')
        ax.set_title('Predicted vs Actual Ratings')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def plot_residuals(y_true: np.ndarray, y_pred: np.ndarray,
                       figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot residuals."""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Residual scatter plot
        axes[0].scatter(y_pred, residuals, alpha=0.6, s=50)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Value')
        axes[0].set_ylabel('Residual')
        axes[0].set_title('Residual Plot')
        axes[0].grid(True, alpha=0.3)
        
        # Residual histogram
        axes[1].hist(residuals, bins=30, edgecolor='black', alpha=0.7)
        axes[1].set_xlabel('Residual')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Residuals')
        
        plt.tight_layout()
        
        return fig


class AssociationVisualizer:
    """Visualize association rules."""
    
    @staticmethod
    def plot_rule_metrics(rules: pd.DataFrame, n_top: int = 10,
                          figsize: Tuple = (12, 6)) -> plt.Figure:
        """Plot top association rules by lift."""
        top_rules = rules.head(n_top).copy()
        top_rules['rule'] = top_rules.apply(
            lambda row: f"{','.join(list(row['antecedents'])[:2])} => {','.join(list(row['consequents'])[:2])}",
            axis=1
        )
        
        fig, axes = plt.subplots(1, 2, figsize=figsize)
        
        # Confidence
        axes[0].barh(range(len(top_rules)), top_rules['confidence'], color='skyblue')
        axes[0].set_yticks(range(len(top_rules)))
        axes[0].set_yticklabels(top_rules['rule'], fontsize=9)
        axes[0].set_xlabel('Confidence')
        axes[0].set_title('Top Rules - Confidence')
        axes[0].invert_yaxis()
        
        # Lift
        axes[1].barh(range(len(top_rules)), top_rules['lift'], color='lightcoral')
        axes[1].set_yticks(range(len(top_rules)))
        axes[1].set_yticklabels(top_rules['rule'], fontsize=9)
        axes[1].set_xlabel('Lift')
        axes[1].set_title('Top Rules - Lift')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        
        return fig


class TopicVisualizer:
    """Visualize topic modeling results."""
    
    @staticmethod
    def plot_topics(topics: Dict, figsize: Tuple = (14, 8)) -> plt.Figure:
        """Plot top words for each topic."""
        n_topics = len(topics)
        n_cols = 3
        n_rows = (n_topics + n_cols - 1) // n_cols
        
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = axes.flatten() if n_topics > 1 else [axes]
        
        for idx, (topic_id, words) in enumerate(topics.items()):
            words_list = [w[0] for w in words[:10]]
            weights = [w[1] for w in words[:10]]
            
            axes[idx].barh(words_list, weights, color='steelblue')
            axes[idx].set_title(f'Topic {topic_id}')
            axes[idx].invert_yaxis()
        
        # Hide unused subplots
        for idx in range(n_topics, len(axes)):
            axes[idx].axis('off')
        
        plt.tight_layout()
        
        return fig
    
    @staticmethod
    def plot_wordcloud(texts: list, title: str = "WordCloud",
                       figsize: Tuple = (12, 6)) -> plt.Figure:
        """Generate word cloud from texts."""
        text = ' '.join(texts)
        wordcloud = WordCloud(width=1200, height=600, background_color='white').generate(text)
        
        fig, ax = plt.subplots(figsize=figsize)
        ax.imshow(wordcloud, interpolation='bilinear')
        ax.axis('off')
        ax.set_title(title, fontsize=16)
        
        plt.tight_layout()
        
        return fig


class SemiSupervisedVisualizer:
    """Visualize semi-supervised learning results."""
    
    @staticmethod
    def plot_learning_curve(label_fractions: list, train_scores: list,
                           test_scores: list, f1_scores: list,
                           figsize: Tuple = (10, 6)) -> plt.Figure:
        """Plot learning curve."""
        fig, ax = plt.subplots(figsize=figsize)
        
        ax.plot(label_fractions, train_scores, marker='o', label='Train Accuracy', linewidth=2)
        ax.plot(label_fractions, test_scores, marker='s', label='Test Accuracy', linewidth=2)
        ax.plot(label_fractions, f1_scores, marker='^', label='F1-Score', linewidth=2)
        
        ax.set_xlabel('Labeled Data Fraction')
        ax.set_ylabel('Score')
        ax.set_title('Learning Curve - Semi-Supervised Learning')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim([0, 1])
        
        plt.tight_layout()
        
        return fig


if __name__ == "__main__":
    # Test
    y_true = np.array([0, 1, 1, 0, 1, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 0, 1, 0, 1, 1])
    
    fig = ClassificationVisualizer.plot_confusion_matrix(y_true, y_pred)
    plt.show()
