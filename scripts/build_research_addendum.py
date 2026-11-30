"""Build a research results addendum from completed experiment artifacts."""
import json
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]


def read(name):
    return json.loads((ROOT/"results"/name).read_text(encoding="utf-8"))


def main():
    matrix=read("transfer_matrix.json")
    if len({(r["target"],r["seed"]) for r in matrix})!=6:
        raise ValueError("Expected both transfer directions and all three seeds")
    lines=["# Verification harness experiment results", "",
           "## Cross-project defect detection", "",
           "Each model trained for two epochs. Seeds were 42, 43 and 44. The source project's validation split selected the checkpoint and balanced-accuracy cutoff. The target project's test split supplied the final score.", "",
           "| Test project | Functions | Mean accuracy | Mean recall (range) | Mean F1 |",
           "|---|---:|---:|---:|---:|"]
    for project in ("qemu","FFmpeg"):
        runs=[r for r in matrix if r["target"]==project]
        recalls=[r["metrics"]["recall"] for r in runs]
        lines.append(f"| {project} | {runs[0]['count']} | {mean(r['metrics']['accuracy'] for r in runs):.2%} | {mean(recalls):.2%} ({min(recalls):.2%}–{max(recalls):.2%}) | {mean(r['metrics']['f1_score'] for r in runs):.3f} |")
    lines += ["","The range describes seed variation on these two projects. It cannot estimate variability across a population of repositories.", "",
              "## Matched tuning methods", "",
              "Both methods used the same 1,011 cleaned FFmpeg functions, seed, shuffle schedule, learning rate, effective batch size and two-epoch budget. Full tuning and LoRA were each evaluated on 1,756 QEMU functions. This small-data comparison does not isolate the cause of the historical Microsoft baseline gap.","",
              "| Method | Accuracy | Recall | F1 | F1 at fixed 0.5 |","|---|---:|---:|---:|"]
    for row in read("matched_tuning.json"):
        m=row["metrics"]
        lines.append(f"| {row['method']} | {m['accuracy']:.2%} | {m['recall']:.2%} | {m['f1_score']:.3f} | {row['fixed']['f1']:.3f} |")
    lines+=["","## Generated repairs","","Two instruction-tuned checkpoints from the Qwen2.5-Coder family used the same 30 public scalar C tasks. Each task supplied one visible example. The generator could not see the reserved checks. The evaluator accepted only a single integer return expression. It counted format failures, compile failures and test failures against the assigned task. Paired arms reused identical generations for identical prompts and seeds. Calls in the tables are logical model attempts, including reused samples.","",
            "The first prompt requested a complete function. After observing output-format failures, a follow-up supplied the function prefix. That follow-up is exploratory. Output caps were 96 tokens per attempt. Feedback changes prompt length and stopping early changes total cost.","",
            "| Model | Prompt | Policy | Visible passes | Visible + reserved | Full bounded domain | Attempts |","|---|---|---|---:|---:|---:|---:|"]
    notes=[]
    for size in ("05","15"):
        for prompt,stem in [("complete function",f"qwen{size}"),("function prefix",f"qwen{size}_prefill")]:
            s=read(stem+"_summary.json")
            domains=read(stem+"_domains.json")
            for arm,metrics in s["arms"].items():
                exhaustive=sum(r["domain_pass"] for r in domains if r["arm"]==arm)
                lines.append(f"| {int(size)/10:.1f}B | {prompt} | {arm} | {metrics['accepted']} | {metrics['solved']} | {exhaustive} | {metrics['calls']} |")
            for pair in s["paired"]:
                notes.append(f"| {int(size)/10:.1f}B | {prompt} | {pair['second']} vs {pair['first']} | {pair['second_only']} | {pair['first_only']} | {pair['exact_two_sided_p']:.3f} |")
    lines+=["","The domain column checks every integer in the specified bounded range using a separately written Python oracle. Those checks were added during the study and were unavailable to the repair loop. They do not cover all possible C inputs.","",
        "| Model | Prompt | Paired comparison | Second policy alone succeeds | First policy alone succeeds | Exact two-sided p |","|---|---|---|---:|---:|---:|",*notes,"",
        "The paired counts use the original reserved tests. The single sampling schedule, correlated task families, two related model checkpoints and small public pilot limit generalization.","",
        "## Dataset and context audit",""]
    clones=read("renamed_clone_audit.json")
    pairs=read("pilot_detector_pairs.json")
    lines += [f"Identifier normalization found {clones['test']['matched_train']['functions']} test functions with a candidate match in training. This heuristic preserves literals and repeated identifier structure. Some matches may have different semantics. The matched tuning experiment used this filter, while the six transfer experiments used the original exact-code cleaning.",
              "",f"Among {pairs['tasks']} functional repairs, the detector score dropped on {pairs['lower_score_after']} and the label stayed the same on {pairs['same_label']}. These are functional examples, so a higher defect score alone does not establish a security classification error.",
              "", "Six linked C fixtures held the callee text fixed and changed the caller. All six originals failed their behavior tests and all six reference versions passed. A detector seeing only the callee necessarily receives identical inputs in each pair. The experiment motivates supplying caller context; it does not establish that adding context improves learned predictions.",
              "", "## Reproduction","", "Use scripts/run_transfer_matrix.py for cross-project runs, scripts/compare_tuning_methods.py for the matched tuning study, and scripts/benchmark_local_coder.py with each local checkpoint for the repair trials. Pass --prefill for the follow-up condition. scripts/summarize_repair_trials.py computes paired outcomes and scripts/evaluate_repair_domains.py checks bounded domains. Classifier weights and the two downloaded generator checkpoints reside under .artifacts. Each repair trial records its model weight hash."]
    (ROOT/"RESEARCH_RESULTS_ADDENDUM.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
