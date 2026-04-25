import os
import sys
import time
import pandas as pd
from credit_scoring_model import CreditScoringPipeline

def clear_screen():
    os.system('cls' if os.name == 'nt' else 'clear')

def wait_for_user(prompt="Press Enter to continue..."):
    print(f"\n[PAUSED] {prompt}")
    input()

def print_header(text):
    print("\n" + "="*80)
    print(f" STEP: {text}")
    print("="*80)

def main():
    clear_screen()
    print("\n" + "*"*80)
    print("*" + " "*78 + "*")
    print("*" + "  CREDIT SCORING MODEL - INTERACTIVE STEP-BY-STEP TRAINING  ".center(78) + "*")
    print("*" + " "*78 + "*")
    print("*"*80)
    
    pipeline = CreditScoringPipeline('./german_credit_data.csv')
    
    steps = [
        ("Load Data", pipeline.load_data, "Loading raw data from CSV"),
        ("Explore Data", pipeline.explore_data, "Analyzing distributions and missing values"),
        ("Create Target Variable", pipeline.create_target_variable, "Engineering the 'Risk' binary target"),
        ("Preprocess Features", pipeline.preprocess_features, "Handling missing values and initial cleaning"),
        ("Engineer Features", pipeline.engineer_features, "Creating age groups and stability scores"),
        ("Prepare Training Data", pipeline.prepare_training_data, "Encoding, splitting, and scaling data"),
        ("Train Logistic Regression", pipeline.train_logistic_regression, "Training baseline linear model"),
        ("Train Random Forest", pipeline.train_random_forest, "Training ensemble tree-based model"),
        ("Train Gradient Boosting", pipeline.train_gradient_boosting, "Training sequential boosting model"),
        ("Compare Models", pipeline.compare_models, "Evaluating metrics across all models"),
        ("Save Artifacts", pipeline.save_models, "Persisting models and plots to disk")
    ]
    
    for i, (name, func, desc) in enumerate(steps, 1):
        print_header(f"{i}/{len(steps)} - {name}")
        print(f"Goal: {desc}")
        
        wait_for_user(f"Execute {name}")
        
        start_time = time.time()
        result = func()
        duration = time.time() - start_time
        
        print(f"\n[DONE] {name} completed in {duration:.2f} seconds.")
        
        if result is not None and isinstance(result, pd.DataFrame):
            print(f"\nPreview of data (shape {result.shape}):")
            print(result.head())
            
        time.sleep(0.5)

    print("\n" + "*"*80)
    print("  CONGRATULATIONS! Pipeline execution complete.  ".center(80))
    print("*"*80)
    print("\nGenerated files in current directory:")
    for f in os.listdir('.'):
        if f.endswith('.pkl') or f.endswith('.png'):
            print(f"  - {f}")
    print("\n")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nExecution interrupted by user. Exiting...")
        sys.exit(0)
    except Exception as e:
        print(f"\n\n[ERROR] An error occurred: {e}")
        sys.exit(1)
