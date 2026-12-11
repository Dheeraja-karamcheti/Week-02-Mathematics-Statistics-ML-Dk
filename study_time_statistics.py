"""Week 02: Mathematics & Statistics for Machine Learning."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

study_hours = np.array([1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0])
quiz_marks = np.array([42, 48, 55, 62, 68, 74, 81, 88])

def descriptive_statistics(values):
    values = np.asarray(values, dtype=float)
    return {
        "mean": np.mean(values),
        "median": np.median(values),
        "population_variance": np.var(values, ddof=0),
        "sample_variance": np.var(values, ddof=1),
        "population_std": np.std(values, ddof=0),
        "sample_std": np.std(values, ddof=1),
    }

def dot_product(a, b):
    return float(np.dot(np.asarray(a, dtype=float), np.asarray(b, dtype=float)))

def safe_correlation(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.size != b.size:
        raise ValueError("Correlation requires paired lists of equal length.")
    if np.std(a) == 0 or np.std(b) == 0:
        return None
    return float(np.corrcoef(a, b)[0, 1])

def gradient_descent(x, y, learning_rate, iterations=1000):
    """Batch gradient descent for y = slope*x + intercept, using standardized data."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    x_std, y_std = np.std(x), np.std(y)
    if x_std == 0 or y_std == 0:
        raise ValueError("Gradient descent requires non-constant x and y.")
    xs, ys = (x - np.mean(x)) / x_std, (y - np.mean(y)) / y_std
    slope = intercept = 0.0
    losses = []
    n = len(xs)
    for _ in range(iterations):
        errors = slope * xs + intercept - ys
        losses.append(float(np.mean(errors ** 2)))
        slope_gradient = (2 / n) * np.dot(errors, xs)
        intercept_gradient = (2 / n) * np.sum(errors)
        slope -= learning_rate * slope_gradient
        intercept -= learning_rate * intercept_gradient
    final_loss = float(np.mean((slope * xs + intercept - ys) ** 2))
    return losses, final_loss

def main():
    lines = [
        "WEEK 02 — STUDY-TIME STATISTICS",
        f"Study hours: {study_hours.tolist()}",
        f"Quiz marks:  {quiz_marks.tolist()}",
        "",
        "Descriptive statistics for study hours:",
    ]
    stats = descriptive_statistics(study_hours)
    lines.extend(f"  {name}: {value:.4f}" for name, value in stats.items())
    lines += [
        "",
        "Paired observations:",
        f"  dot product (hours · marks): {dot_product(study_hours, quiz_marks):.4f}",
        f"  population covariance: {np.cov(study_hours, quiz_marks, ddof=0)[0, 1]:.4f}",
        f"  Pearson correlation: {safe_correlation(study_hours, quiz_marks):.4f}",
        f"  small-vector dot product [1,2,3] · [4,5,6]: {dot_product([1,2,3], [4,5,6]):.4f}",
        "",
        "Gradient descent (1000 iterations; standardized x and y):",
    ]
    plt.figure(figsize=(8, 5))
    final_losses = {}
    for rate in (0.01, 0.1):
        losses, final_loss = gradient_descent(study_hours, quiz_marks, rate)
        final_losses[rate] = final_loss
        lines.append(f"  learning rate {rate}: final MSE = {final_loss:.8f}")
        plt.plot(range(1, len(losses) + 1), losses, label=f"learning rate = {rate}")
    plt.title("Gradient Descent: Loss vs Iteration")
    plt.xlabel("Iteration")
    plt.ylabel("Mean Squared Error")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "loss_vs_iteration.png", dpi=160)
    plt.close()

    outlier = study_hours.copy()
    outlier[-1] = 25.0
    original_stats = descriptive_statistics(study_hours)
    outlier_stats = descriptive_statistics(outlier)
    lines += [
        "",
        "Outlier experiment (replace 5.0 with 25.0):",
        f"  mean: {original_stats['mean']:.4f} -> {outlier_stats['mean']:.4f}",
        f"  median: {original_stats['median']:.4f} -> {outlier_stats['median']:.4f}",
        f"  population variance: {original_stats['population_variance']:.4f} -> {outlier_stats['population_variance']:.4f}",
        "",
        "Constant-vector test:",
        "  vector: [5, 5, 5, 5, 5, 5, 5, 5]",
        "  standard deviation: 0.0000",
        f"  correlation with quiz marks: {safe_correlation(np.repeat(5.0, 8), quiz_marks)}",
        "",
        "Interpretation:",
        "  The synthetic data show a strong positive association between study hours and quiz marks.",
        "  Correlation describes association; it does not prove that study time caused higher marks.",
        "  The outlier pulls the mean upward and greatly increases variance, while the median is unchanged.",
        "  Both learning rates reduce loss; 0.1 converges faster than 0.01 in this example.",
        "  Correlation is undefined for a constant vector because its standard deviation is zero.",
        "",
        "Variance convention: population variance/std use ddof=0; sample variance/std use ddof=1.",
    ]
    output = "\n".join(lines) + "\n"
    (OUTPUT_DIR / "actual_output.txt").write_text(output, encoding="utf-8")
    print(output)

if __name__ == "__main__":
    main()
