from pipelines.training_pipeline import TrainingPipeline

if __name__ == "__main__":
    pipeline = TrainingPipeline()
    metrics = pipeline.run()
    print("Training Metrics:")
    print(metrics)
