"""Write final_numbers.json (slides) and final_numbers.tex (paper) from numbers.json plus test results."""
import json, os, sys
D = os.path.dirname(os.path.abspath(__file__))
base = json.load(open(os.path.join(D, "numbers.json")))
T = json.load(open(os.path.join(D, "test_results.json")))  # IAmbpp, IAmbppfirst, ... (floats), IAgen may be null
out = dict(base); out.update(T)
out["journey"] = [["Base\ngreedy", 35.7], ["Base\n+ retries", 73.4], ["Fine-tuned\ngreedy", 68.8],
                  ["IA3\n+ retries", T["IAmbpp"]], ["Ensemble\n+ retries", T["ENSmbpp"]]]
# paper Fig. 7 uses the Table V first-try values so the figure and the table agree
out["journey_report"] = [["Base\nfirst try", 33.2], ["Base\n+ retries", 73.4], ["IA3\nfirst try", T["IAmbppfirst"]],
                         ["IA3\n+ retries", T["IAmbpp"]], ["Ensemble\n+ retries", T["ENSmbpp"]]]
json.dump(out, open(os.path.join(D, "final_numbers.json"), "w"), indent=1)
base["journey"] = out["journey"]; base["journey_report"] = out["journey_report"];json.dump(base, open(os.path.join(D, "numbers.json"), "w"), indent=1)
fmt = lambda v: "--" if v is None else f"{v:.1f}"
with open(os.path.join(D, "final_numbers.tex"), "w") as f:
    for k in ["IAmbpp", "IAmbppfirst", "IAmbppsd", "IAhe", "IAhefirst", "IAhesd", "IAmbpplucky", "ENSmbpp", "ENShe", "IAgen"]:
        f.write("\\newcommand{\\%s}{%s}\n" % (k, fmt(T.get(k))))
print(json.dumps(T))
