from pathlib import Path
import ast, shutil

p = Path("app.py")
q = Path("upload_dashboard.py")

source = p.read_text(encoding="utf-8-sig")
launcher = q.read_text(encoding="utf-8-sig")

algorithm = r'''
# AWARE_HILL_CLIMBING_V1

def hill_climbing_threshold(light_probs, heavy_probs, labels):

    # Search space: candidate confidence thresholds
    grid = np.arange(20)*0.025 + 0.50

    confidence = light_probs.max(axis=1)

    light_class = light_probs.argmax(axis=1)
    heavy_class = heavy_probs.argmax(axis=1)

    cache = {}

    # Evaluation function
    def evaluate(i):

        if i not in cache:

            escalate = confidence < grid[i]

            predicted = np.where(
                escalate, heavy_class, light_class
            )

            accuracy = float(
                (predicted == labels).mean()
            )

            heavy_rate = float(escalate.mean())

            utility = accuracy - 0.02 * heavy_rate

            cache[i] = (utility, accuracy, heavy_rate)

        return cache[i][0]

    best = None
    paths = []

    # Multi-start Hill Climbing
    for start in (0, 5, 10, 15, 19):

        current = start
        path = [current]

        evaluate(current)

        while True:

            # Generate neighboring states
            neighbors = [
                j for j in (current-1, current+1)
                if 0 <= j < len(grid)
            ]

            # Select the best neighboring state
            neighbor = max(neighbors, key=evaluate)

            # Stop at a local maximum
            if evaluate(neighbor) <= evaluate(current) + 1e-12:
                break

            current = neighbor
            path.append(current)

        paths.append([
            round(float(grid[j])*100,1)
            for j in path
        ])

        if best is None or evaluate(current) > evaluate(best):
            best = current

    utility, accuracy, heavy_rate = cache[best]

    return {
        "algorithm":"Multi-start Hill Climbing",
        "threshold":float(grid[best]),
        "validation_accuracy":accuracy,
        "validation_heavy_rate":heavy_rate,
        "utility":utility,
        "evaluated_states":len(cache),
        "total_states":len(grid),
        "paths_percent":paths
    }


search_info = hill_climbing_threshold(L, H, yv)

t = search_info["threshold"]

print("AI Local Search: Hill Climbing", flush=True)

print(
    "Selected threshold: {:.1f}%".format(t*100),
    flush=True
)

print(
    "Search paths:",
    search_info["paths_percent"],
    flush=True
)

Path("results").mkdir(exist_ok=True)

Path("results/hill_climbing.json").write_text(
    json.dumps(search_info,indent=2)
)
'''

if "# AWARE_HILL_CLIMBING_V1" not in source:

    tree = ast.parse(source)

    candidates = [
        node for node in tree.body
        if isinstance(node,ast.Assign)
        and any(
            isinstance(t,ast.Name) and t.id=="t"
            for t in node.targets
        )
        and isinstance(node.value,ast.Call)
        and isinstance(node.value.func,ast.Name)
        and node.value.func.id=="max"
    ]

    if len(candidates)!=1:
        raise RuntimeError(
            "Original threshold assignment not found."
        )

    node = candidates[0]

    lines = source.splitlines(keepends=True)

    new_source = (
        "".join(lines[:node.lineno-1])
        + algorithm + "\n"
        + "".join(lines[node.end_lineno:])
    )

else:
    new_source = source


display = r'''
# AWARE_HILL_CLIMBING_PANEL_V1

info = app.search_info

search_panel = f"""

<section style="border-left:4px solid #087e74;background:#edf8f5">

<h2>AI Search Algorithm: Hill Climbing</h2>

<p><b>Optimized confidence threshold:</b>
{info["threshold"]*100:.1f}%</p>

<p><b>Validation accuracy:</b>
{info["validation_accuracy"]*100:.2f}%</p>

<p><b>Heavy model usage on validation:</b>
{info["validation_heavy_rate"]*100:.2f}%</p>

<p><b>Search states evaluated:</b>
{info["evaluated_states"]} / {info["total_states"]}</p>

<p>Objective = validation accuracy - 0.02 x heavy model usage.</p>

<p>The algorithm explores neighboring thresholds and moves only when utility improves.</p>

<pre>Search paths (%): {info["paths_percent"]}</pre>

</section>
"""

app.HTML = app.HTML.replace(
    "</main>",
    search_panel+"</main>",
    1
)
'''

if "# AWARE_HILL_CLIMBING_PANEL_V1" not in launcher:

    tree = ast.parse(launcher)

    nodes = [
        n for n in tree.body
        if isinstance(n,ast.Assign)
        and any(
            isinstance(t,ast.Attribute)
            and t.attr=="HTML"
            and isinstance(t.value,ast.Name)
            and t.value.id=="app"
            for t in n.targets
        )
    ]

    if len(nodes)!=1:
        raise RuntimeError(
            "Dashboard HTML assignment not found."
        )

    lines = launcher.splitlines(keepends=True)

    end = nodes[0].end_lineno

    new_launcher = (
        "".join(lines[:end])
        + display + "\n"
        + "".join(lines[end:])
    )

else:
    new_launcher = launcher


compile(new_source,str(p),"exec")
compile(new_launcher,str(q),"exec")

for f,old,new in [
    (p,source,new_source),
    (q,launcher,new_launcher)
]:

    if old!=new:

        backup = f.with_name(
            f.stem+"_before_hill"+f.suffix
        )

        if not backup.exists():
            shutil.copy2(f,backup)

        f.write_text(new,encoding="utf-8")

print("Hill Climbing added successfully.")
print("Existing CNN models and image upload preserved.")

