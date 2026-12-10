import argparse
import numpy as np
import pandas as pd

def compute_det_curve(target_scores, nontarget_scores):
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind='mergesort')
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))

    return frr, far, thresholds

def compute_eer(target_scores, nontarget_scores):
    frr, far, thresholds = compute_det_curve(target_scores, nontarget_scores)
    abs_diffs = np.abs(frr - far)
    min_index = np.argmin(abs_diffs)
    eer = np.mean((frr[min_index], far[min_index]))
    return eer, thresholds[min_index]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--asv-score-file", required=True)
    parser.add_argument("--target-protocol", required=True)
    parser.add_argument("--output-file", required=True)
    args = parser.parse_args()

    # Read protocol file: SPEAKER_ID UTT_ID - SYSTEM_ID LABEL
    protocol = pd.read_csv(args.target_protocol, sep=' ', header=None)
    
    # Read scores file: UTT_ID SCORE
    scores = pd.read_csv(args.asv_score_file, sep=' ', header=None)

    # Merge on utterance ID
    merged = pd.merge(protocol, scores, left_on=1, right_on=0)
    
    # Target (bona fide) vs Non-target (spoof)
    target_scores = merged.loc[merged[4] == "bonafide", "1_y"].values
    nontarget_scores = merged.loc[merged[4] == "spoof", "1_y"].values
    
    if len(target_scores) == 0 or len(nontarget_scores) == 0:
        print("Error: No scores found for one of the classes.")
        return

    eer, threshold = compute_eer(target_scores, nontarget_scores)
    eer_percent = eer * 100.0

    output_str = f"Official EER: {eer_percent:.4f}%\n"
    with open(args.output_file, "w") as f:
        f.write(output_str)

    print(output_str)

if __name__ == "__main__":
    main()
