"""Fill MechEvalAgent prompts/template_human/*.txt for one repo.

Same substitution as MechEvalAgent/evaluation_prompt_construct.py --human
(that script does not run as published: prompts_dir is not an f-string and the
final call passes arguments in the wrong positions; str.format also fails on
the JSON braces in the templates). One path fix is applied:
the stale HF cache location /net/projects2/chai-lab/shared_models (storage that
no longer exists) is replaced by /net/spaces/chenhao/chai-lab/shared_models.
"""
import sys, os
tmpl_dir, repo_path, out_dir = sys.argv[1:4]
os.makedirs(out_dir, exist_ok=True)
for name in ["code_evaluation.txt", "consistency_evaluation.txt", "generalization_test.txt",
             "replicator_model.txt", "replicator_evaluator.txt"]:
    text = open(os.path.join(tmpl_dir, name)).read()
    repl = {"REPO_PATH": repo_path}
    if name == "replicator_evaluator.txt":
        repl["REPLICATION_PATH"] = os.path.join(repo_path, "evaluation", "replications")
    # str.format() fails on these templates (they contain literal JSON braces),
    # so placeholders are replaced literally.
    for k, v in repl.items():
        text = text.replace("{" + k + "}", v)
    text = text.replace("/net/projects2/chai-lab/shared_models", "/net/spaces/chenhao/chai-lab/shared_models")
    open(os.path.join(out_dir, name), "w").write(text)
    print("wrote", os.path.join(out_dir, name))
