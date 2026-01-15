import pandas as pd
import numpy as np
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


class ReportGenerator:
    """Generate comprehensive text reports."""
    
    @staticmethod
    def association_rules_report(pos_rules: pd.DataFrame, neg_rules: pd.DataFrame,
                                 n_rules: int = 10) -> str:
        """Generate association rules report."""
        report = "ASSOCIATION RULES ANALYSIS\n"
        report += "=" * 80 + "\n\n"
        
        # Positive rules
        report += "POSITIVE REVIEWS (High Ratings) - Top Rules\n"
        report += "-" * 80 + "\n"
        
        if len(pos_rules) > 0:
            for idx, (_, row) in enumerate(pos_rules.head(n_rules).iterrows()):
                antecedents = ', '.join(row['antecedents'])
                consequents = ', '.join(row['consequents'])
                report += f"{idx+1}. {antecedents} => {consequents}\n"
                report += f"   Support: {row['support']:.4f}, Confidence: {row['confidence']:.4f}, Lift: {row['lift']:.4f}\n\n"
        else:
            report += "No rules found for positive reviews.\n\n"
        
        # Negative rules
        report += "\nNEGATIVE REVIEWS (Low Ratings) - Top Rules\n"
        report += "-" * 80 + "\n"
        
        if len(neg_rules) > 0:
            for idx, (_, row) in enumerate(neg_rules.head(n_rules).iterrows()):
                antecedents = ', '.join(row['antecedents'])
                consequents = ', '.join(row['consequents'])
                report += f"{idx+1}. {antecedents} => {consequents}\n"
                report += f"   Support: {row['support']:.4f}, Confidence: {row['confidence']:.4f}, Lift: {row['lift']:.4f}\n\n"
        else:
            report += "No rules found for negative reviews.\n\n"
        
        return report
    
    @staticmethod
    def clustering_report(cluster_info: dict, cluster_names: dict = None) -> str:
        """Generate clustering report."""
        report = "CLUSTERING ANALYSIS\n"
        report += "=" * 80 + "\n\n"
        
        # Cluster sizes
        report += "CLUSTER SIZES\n"
        report += "-" * 40 + "\n"
        for cluster_id, size in cluster_info.get('cluster_sizes', {}).items():
            name = cluster_names.get(cluster_id, f"Cluster {cluster_id}") if cluster_names else f"Cluster {cluster_id}"
            report += f"{name}: {size} documents\n"
        
        # Top terms
        if 'top_terms' in cluster_info:
            report += "\nCLUSTER INTERPRETATIONS (Top Terms)\n"
            report += "-" * 40 + "\n"
            for cluster_id, terms in cluster_info['top_terms'].items():
                name = cluster_names.get(cluster_id, f"Cluster {cluster_id}") if cluster_names else f"Cluster {cluster_id}"
                report += f"{name}: {', '.join(terms[:5])}\n"
        
        # Representative documents
        if 'representative_docs' in cluster_info:
            report += "\nREPRESENTATIVE DOCUMENTS\n"
            report += "-" * 40 + "\n"
            for cluster_id, docs in cluster_info['representative_docs'].items():
                name = cluster_names.get(cluster_id, f"Cluster {cluster_id}") if cluster_names else f"Cluster {cluster_id}"
                report += f"{name}: {len(docs)} representative documents\n"
        
        return report
    
    @staticmethod
    def classification_report(metrics: dict, model_name: str = "Classifier") -> str:
        """Generate classification report."""
        report = f"SENTIMENT CLASSIFICATION REPORT - {model_name}\n"
        report += "=" * 80 + "\n\n"
        
        report += "OVERALL METRICS\n"
        report += "-" * 40 + "\n"
        report += f"Accuracy: {metrics['accuracy']:.4f}\n"
        report += f"F1-Score (Macro): {metrics['f1_macro']:.4f}\n"
        report += f"F1-Score (Weighted): {metrics['f1_weighted']:.4f}\n"
        
        if 'confusion_matrix' in metrics:
            report += "\nCONFUSION MATRIX\n"
            report += "-" * 40 + "\n"
            cm = np.array(metrics['confusion_matrix'])
            report += str(cm) + "\n"
        
        if 'classification_report' in metrics:
            report += "\nDETAILED CLASSIFICATION REPORT\n"
            report += "-" * 40 + "\n"
            cr = metrics['classification_report']
            for label, values in cr.items():
                if label not in ['accuracy', 'macro avg', 'weighted avg']:
                    report += f"Class {label}:\n"
                    report += f"  Precision: {values['precision']:.4f}\n"
                    report += f"  Recall: {values['recall']:.4f}\n"
                    report += f"  F1-Score: {values['f1-score']:.4f}\n"
        
        return report
    
    @staticmethod
    def error_analysis_report(errors: dict, model_name: str = "Classifier") -> str:
        """Generate error analysis report."""
        report = f"ERROR ANALYSIS - {model_name}\n"
        report += "=" * 80 + "\n\n"
        
        report += f"Total Errors: {errors['total_errors']}\n"
        report += f"Error Rate: {errors['error_rate']:.4f}\n\n"
        
        if 'error_by_length' in errors:
            report += "ERRORS BY TEXT LENGTH\n"
            report += "-" * 40 + "\n"
            length_info = errors['error_by_length']
            report += f"Mean Length: {length_info['mean_length']:.2f}\n"
            report += f"Short Reviews (<5 words): {length_info.get('short', 0)}\n"
            report += f"Long Reviews (>100 words): {length_info.get('long', 0)}\n"
        
        if 'error_by_rarity' in errors:
            report += "\nERRORS BY WORD RARITY\n"
            report += "-" * 40 + "\n"
            rarity_info = errors['error_by_rarity']
            report += f"Mean Word Frequency: {rarity_info['mean_word_freq']:.2f}\n"
            report += f"Rare Word Errors: {rarity_info.get('rare_words', 0)}\n"
        
        return report
    
    @staticmethod
    def regression_report(results_summary: pd.DataFrame, best_model: str = None) -> str:
        """Generate regression report."""
        report = "RATING REGRESSION ANALYSIS\n"
        report += "=" * 80 + "\n\n"
        
        report += "MODEL PERFORMANCE COMPARISON\n"
        report += "-" * 80 + "\n"
        report += results_summary.to_string(index=False) + "\n\n"
        
        if best_model:
            report += f"BEST MODEL: {best_model}\n"
        
        return report
    
    @staticmethod
    def semi_supervised_report(learning_curve_results: dict) -> str:
        """Generate semi-supervised learning report."""
        report = "SEMI-SUPERVISED LEARNING ANALYSIS\n"
        report += "=" * 80 + "\n\n"
        
        report += "LEARNING CURVE - Effect of Labeled Data Percentage\n"
        report += "-" * 80 + "\n"
        report += "Label% | Train Acc | Test Acc | F1-Score\n"
        report += "-" * 80 + "\n"
        
        for label_frac, train_score, test_score, f1 in zip(
            learning_curve_results['label_fractions'],
            learning_curve_results['train_scores'],
            learning_curve_results['test_scores'],
            learning_curve_results['f1_scores']
        ):
            report += f"{label_frac*100:6.1f} | {train_score:8.4f} | {test_score:8.4f} | {f1:8.4f}\n"
        
        report += "\n"
        
        return report
    
    @staticmethod
    def topic_report(topics: dict, n_words: int = 10) -> str:
        """Generate topic modeling report."""
        report = "TOPIC MODELING ANALYSIS\n"
        report += "=" * 80 + "\n\n"
        
        for topic_id, words in topics.items():
            top_words = [word for word, _ in words[:n_words]]
            report += f"Topic {topic_id}: {', '.join(top_words)}\n"
        
        report += "\n"
        
        return report


if __name__ == "__main__":
    # Test
    metrics = {
        'accuracy': 0.85,
        'f1_macro': 0.82,
        'f1_weighted': 0.84,
        'confusion_matrix': [[50, 10], [15, 45]]
    }
    
    print(ReportGenerator.classification_report(metrics, "Logistic Regression"))
