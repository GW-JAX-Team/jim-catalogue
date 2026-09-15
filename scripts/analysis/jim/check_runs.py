import subprocess, os, glob, re
from datetime import datetime
from collections import defaultdict

OUTDIR  = "/home/cng/projects/jim-catalogue/outdir/IMRPhenomXPHM"
SCRIPTS = "/gpfs/home4/cng/projects/jim-catalogue/scripts/analysis/jim/slurm_scripts"
SUBMIT  = "/gpfs/home4/cng/projects/jim-catalogue/scripts/analysis/jim/submit.sh"

samplers = {
    "flowmc":          "batch_NTL-20",
    "blackjax-ns-aw":  "batch_Nlive-1k",
    "blackjax-nss":    "batch_Nlive-1k",
    "blackjax-swig":   "batch_Nlive-500",
    "blackjax-smc":    "batch_Nparti-5k_TESS-10k",
}

txt = open(SUBMIT).read()
modes = {}
for m, evlist in re.findall(r'-eq (\d+) \]; then.*?EVENT_LIST="([^"]*)"', txt, re.DOTALL):
    evs = re.findall(r'GW\d{6}_\d{6}', evlist)
    if evs: modes[int(m)] = evs

event_modes = defaultdict(set)
for m, evs in modes.items():
    for e in evs:
        event_modes[e].add(m)

def is_done(s, e):
    d = os.path.join(OUTDIR, s, samplers[s], e)
    return (os.path.isfile(d+"/samples.csv") or os.path.isfile(d+"/samples.npz")) and os.path.isfile(d+"/metadata.json")

succeeded, partial = set(), {}
for s in samplers:
    for m, evs in modes.items():
        nd = sum(is_done(s, e) for e in evs)
        if nd == len(evs): succeeded.add((s, m))
        partial[(s, m)] = (nd, len(evs))

# Resolve each running/queued task to (sampler, event, jobid_task, state, reason)
task_se = []
out = subprocess.run(["squeue","--me","-r","-h",
                      "-O","arrayjobid:20,arraytaskid:12,name:45,submittime:25,state:15,reason:40"],
                     capture_output=True, text=True).stdout
for line in out.splitlines():
    p = line.split()
    if len(p) < 6: continue
    jobid, taskid, name, submit, state = p[:5]
    reason = " ".join(p[5:])
    s = next((s for s, rid in samplers.items() if name == f"{s}_{rid}"), None)
    if s is None: continue
    try: st = datetime.strptime(submit, "%Y-%m-%dT%H:%M:%S"); idx = int(taskid)
    except ValueError: continue
    best, bd = None, None
    for c in glob.glob(f"{SCRIPTS}/events_{name}_*.txt"):
        tk = os.path.basename(c)[:-4].split("_")
        try: ct = datetime.strptime(f"{tk[-2]}_{tk[-1]}", "%Y%m%d_%H%M%S")
        except ValueError: continue
        diff = abs((ct-st).total_seconds())
        if bd is None or diff < bd: best, bd = c, diff
    if not best: continue
    lines = [l.strip() for l in open(best) if l.strip()]
    if 1 <= idx <= len(lines):
        task_se.append((s, lines[idx-1], f"{jobid}_{idx}", state, reason))

running_se = {(s, ev) for s, ev, _, st, _ in task_se if st == "RUNNING"}
pending_se = {(s, ev): (st, reason, jt) for s, ev, jt, st, reason in task_se if st != "RUNNING"}

ongoing, mode_running = set(), set()
for s, ev, _, st, _ in task_se:
    for m in event_modes.get(ev, ()):
        ongoing.add((s, m))
        if st == "RUNNING": mode_running.add((s, m))

all_modes = sorted(modes)
print(f"{'sampler':<18}" + "".join(f" m{m:<7}" for m in all_modes))
print("-"*(18+9*len(all_modes)))
leg = {"done":"✓done","ongoing":"~run","none":"✗NONE"}
unc = []
for s in samplers:
    row = f"{s:<18}"
    for m in all_modes:
        c = "done" if (s,m) in succeeded else "ongoing" if (s,m) in ongoing else "none"
        if c == "none": unc.append((s, m, partial[(s,m)]))
        row += f" {leg[c]:<8}"
    print(row)

print("\nNOT covered (neither ongoing nor fully succeeded):")
print("\n".join(f"  {s:<18} mode {m}   ({d}/{t} done)" for s,m,(d,t) in unc) or "  (none)")

dup = defaultdict(list)
for s, ev, jt, st, _ in task_se:
    dup[(s, ev)].append(f"{jt}({st})")
dups = {k:v for k,v in dup.items() if len(v) > 1}
print("\nDUPLICATE (same sampler + same event more than once):")
print("\n".join(f"  {s:<18} {ev}: {', '.join(j)}" for (s,ev),j in sorted(dups.items())) or "  none")

print("\nSTALLED (event not running while its mode+sampler IS running):")
stalled, seen = [], set()
for (s, m) in sorted(mode_running):
    for ev in modes[m]:
        if is_done(s, ev) or (s, ev) in running_se or (s, ev) in seen:
            continue
        seen.add((s, ev))
        if (s, ev) in pending_se:
            st, reason, jt = pending_se[(s, ev)]
            status = f"{st} {reason} [{jt}]"
        else:
            status = "not in queue"
        stalled.append((s, m, ev, status))
print("\n".join(f"  {s:<18} mode {m}  {ev}: {status}" for s,m,ev,status in stalled) or "  none")