import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import yaml
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    def __init__(self, config_path='config/config.yaml'):
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
    
    def calculate_metrics(self, y_true, y_pred):
        """Calculate evaluation metrics"""
        metrics = {
            'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
            'mae': mean_absolute_error(y_true, y_pred),
            'r2_score': r2_score(y_true, y_pred),
            'mape': np.mean(np.abs((y_true - y_pred) / y_true)) * 100
        }
        
        return metrics
    
    def evaluate(self, model, X_test, y_test):
        """Evaluate model performance"""
        logger.info("Evaluating model")
        
        # Make predictions
        y_pred = model.predict(X_test)
        
        # Calculate metrics
        metrics = self.calculate_metrics(y_test, y_pred)
        
        # Log metrics
        logger.info("Model Performance Metrics:")
        for metric_name, metric_value in metrics.items():
            logger.info(f"{metric_name.upper()}: {metric_value:.2f}")
        
        # Log metrics
        for metric_name, metric_value in metrics.items():
            logger.info(f"{metric_name}: {metric_value}")
        
        return metrics, y_pred
    
    def plot_predictions(self, y_true, y_pred, save_path='plots/predictions.png'):
        """Plot actual vs predicted values"""
        plt.figure(figsize=(10, 6))
        plt.scatter(y_true, y_pred, alpha=0.5)
        plt.plot([y_true.min(), y_true.max()], 
                [y_true.min(), y_true.max()], 
                'r--', lw=2)
        plt.xlabel('Actual Price')
        plt.ylabel('Predicted Price')
        plt.title('Actual vs Predicted House Prices')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        
        logger.info(f"Saved predictions plot to {save_path}")
    
    def plot_residuals(self, y_true, y_pred, save_path='plots/residuals.png'):
        """Plot residuals"""
        residuals = y_true - y_pred
        
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Price')
        axes[0].set_ylabel('Residuals')
        axes[0].set_title('Residuals vs Predicted Values')
        
        # Residuals distribution
        axes[1].hist(residuals, bins=50, edgecolor='black')
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].set_title('Distribution of Residuals')
        
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        
        logger.info(f"Saved residuals plot to {save_path}")
    
    def plot_feature_importance(self, importance_df, save_path='plots/feature_importance.png'):
        """Plot feature importance"""
        plt.figure(figsize=(10, 8))
        sns.barplot(data=importance_df.head(15), x='importance', y='feature')
        plt.title('Top 15 Feature Importances')
        plt.xlabel('Importance')
        plt.ylabel('Feature')
        plt.tight_layout()
        plt.savefig(save_path)
        plt.close()
        
        logger.info(f"Saved feature importance plot to {save_path}")
    
    def generate_report(self, metrics, y_true, y_pred, save_path='reports/evaluation_report.txt'):
        """Generate evaluation report"""
        with open(save_path, 'w') as f:
            f.write("=" * 50 + "\n")
            f.write("MODEL EVALUATION REPORT\n")
            f.write("=" * 50 + "\n\n")
            
            f.write("Performance Metrics:\n")
            f.write("-" * 50 + "\n")
            for metric_name, metric_value in metrics.items():
                f.write(f"{metric_name.upper()}: {metric_value:.4f}\n")
            
            f.write("\n" + "=" * 50 + "\n")
            f.write("Prediction Statistics:\n")
            f.write("-" * 50 + "\n")
            f.write(f"Mean Actual Price: ${y_true.mean():,.2f}\n")
            f.write(f"Mean Predicted Price: ${y_pred.mean():,.2f}\n")
            f.write(f"Std Actual Price: ${y_true.std():,.2f}\n")
            f.write(f"Std Predicted Price: ${y_pred.std():,.2f}\n")
            
            residuals = y_true - y_pred
            f.write(f"\nMean Residual: ${residuals.mean():,.2f}\n")
            f.write(f"Std Residual: ${residuals.std():,.2f}\n")
            
            f.write("\n" + "=" * 50 + "\n")
        
        logger.info(f"Saved evaluation report to {save_path}")
    
    def evaluate_and_visualize(self, model, X_test, y_test, feature_names=None):
        """Complete evaluation with visualizations"""
        # Evaluate
        metrics, y_pred = self.evaluate(model, X_test, y_test)
        
        # Create plots directory if it doesn't exist
        import os
        os.makedirs('plots', exist_ok=True)
        os.makedirs('reports', exist_ok=True)
        
        # Generate visualizations
        self.plot_predictions(y_test, y_pred)
        self.plot_residuals(y_test, y_pred)
        
        # Generate report
        self.generate_report(metrics, y_test, y_pred)
        
        return metrics, y_pred

if __name__ == "__main__":
    from model_training import ModelTrainer
    from data_preprocessing import DataPreprocessor
    from feature_engineering import FeatureEngineer
    
    # Load data and model
    preprocessor = DataPreprocessor()
    df = preprocessor.load_data()
    df_processed = preprocessor.preprocess(df)
    
    engineer = FeatureEngineer()
    df_featured = engineer.engineer_features(df_processed)
    
    X_train, X_test, y_train, y_test = preprocessor.split_data(df_featured)
    X_test_scaled = preprocessor.scale_features(X_test, fit=False)
    
    # Load model
    trainer = ModelTrainer()
    model = trainer.load_model()
    
    # Evaluate
    evaluator = ModelEvaluator()
    metrics, y_pred = evaluator.evaluate_and_visualize(
        model, X_test_scaled, y_test, X_test.columns
    )