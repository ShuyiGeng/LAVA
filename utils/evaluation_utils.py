import os
import numpy as np
import pandas as pd

def save_evaluation_results(B, acc_dict, data_manager, output_dir, output_path="results_with_metrics.csv"):
    """
    Save evaluation results for incremental learning, including the accuracy matrix (B), forgetting scores, and final accuracy, and export them to a CSV file.

    Parameters:
    - B (np.ndarray): Accuracy matrix between tasks.
    - acc_dict (dict): Accuracy dictionary, typically returned by evaluate_till_now_accuracy().
    - data_manager: Data manager object that provides task-related information.
    - output_dir (str): Model save directory (used for logging).
    - output_path (str): Path to save the CSV file (default: 'results_with_metrics.csv').
    """
    FT, BWT_list, B_matrix = calculate_forgetting_degree(B)
    final_accs = B_matrix[:, -1]
    A_T = np.nanmean(final_accs)
    A_A = acc_dict["Overall"]["Classification Acc"]

    print(f"\nFinal Average Task Accuracy (A_T): {A_T:.2f}%")
    print(f"Final Average Accuracy (A_A): {A_A:.2f}%")
    print(f"Forgetting (FT): {FT:.2f}%")
    print(f"\nFinal model saved in folder: {output_dir}")

    task_ids = [f"Task-{i}" for i in range(data_manager.nb_tasks)]
    df_B = pd.DataFrame(B_matrix, index=task_ids, columns=task_ids)

    summary = {
        "Final Average Task Accuracy (A_T)": [A_T],
        "Final Average Accuracy (A_A)": [A_A],
        "Forgetting (FT)": [FT],
    }
    df_summary = pd.DataFrame(summary).rename(index={0: "Summary"})

    df_combined = df_B.copy()
    df_combined.loc[""] = [""] * len(df_B.columns)  
    for col, val in df_summary.iloc[0].items():
        df_combined.loc["Summary", col] = val

    output_path = os.path.join(output_dir, output_path)
    df_combined.to_csv(output_path)
    print(f"\nAll results saved to: {output_path}")


def calculate_forgetting_degree(B):
    T = B.shape[0]
    BWT = []
    for i in range(T - 1):
        valid_deltas = [B[i][j] - B[i][i] for j in range(i + 1, T) if not np.isnan(B[i][j])]
        if valid_deltas:
            bwt_i = np.mean(valid_deltas)
            BWT.append(bwt_i)

    FT = np.mean(BWT)

    print("\n====== Forgetting Degree Calculation ======")
    for i, b in enumerate(BWT):
        print(f"BWT_{i}: {b:.2f}%")
    print(f"\nFinal Forgetting Degree F_T: {FT:.2f}%")

    return FT, BWT, B