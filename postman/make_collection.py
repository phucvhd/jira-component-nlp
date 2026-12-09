"""Write the Postman collection for the demo API (``jira-nlp serve``).

Run from the repository root:  python postman/make_collection.py
Import postman/jira-component-nlp.postman_collection.json into Postman
(File > Import). The ``baseUrl`` collection variable points at the server.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from jira_nlp.models.registry import ALL_MODELS  # noqa: E402
from jira_nlp.serve.app import EXAMPLE_ISSUE, MODEL_INFO  # noqa: E402

OUT = ROOT / "postman" / "jira-component-nlp.postman_collection.json"

# Hand-written demo issues (not copied from JIRA), one per kind of component.
EXAMPLES = {
    "Kafka consumer issue": EXAMPLE_ISSUE,
    "Spark SQL issue": {
        "summary": "Wrong result when joining on a decimal column after AQE coalesces partitions",
        "description": ("A left outer join between two DataFrames returns duplicated rows when "
                        "adaptive query execution is on. Disabling "
                        "spark.sql.adaptive.enabled gives the right count."),
        "top_k": 3,
    },
    "Kubernetes issue": {
        "summary": "Executor pods are not deleted when the driver pod is evicted",
        "description": ("Running spark-submit in cluster mode on k8s: after the node is drained, "
                        "the driver restarts but the old executor pods stay in Running state."),
        "top_k": 3,
    },
    "Build issue (with JIRA markup)": {
        "summary": "Upgrade maven-shade-plugin to fix the build on JDK 21",
        "description": ("The build fails during packaging:\n{noformat}\n[ERROR] Failed to execute "
                        "goal org.apache.maven.plugins:maven-shade-plugin:3.4.1:shade\n{noformat}\n"
                        "Bumping the plugin version fixes it. See [the release notes|"
                        "https://maven.apache.org/plugins/maven-shade-plugin/]."),
        "top_k": 3,
    },
}

STATUS_TEST = [
    "pm.test('status is 200', () => pm.response.to.have.status(200));",
]
PREDICT_TEST = STATUS_TEST + [
    "const body = pm.response.json();",
    "pm.test('returns a component', () => pm.expect(body.component).to.be.a('string'));",
    "console.log(body.model, '->', body.component, body.top_k || body.raw_output);",
]


def request(name: str, method: str, path: str, description: str, body: dict | None = None,
            query: list[dict] | None = None, tests: list[str] | None = None) -> dict:
    url = {"raw": "{{baseUrl}}" + path, "host": ["{{baseUrl}}"],
           "path": [p for p in path.split("?")[0].split("/") if p]}
    if query:
        url["query"] = query
        url["raw"] += "?" + "&".join(f"{q['key']}={q['value']}" for q in query)
    req: dict = {"method": method, "header": [], "url": url, "description": description}
    if body is not None:
        req["header"] = [{"key": "Content-Type", "value": "application/json"}]
        req["body"] = {"mode": "raw", "raw": json.dumps(body, indent=2),
                       "options": {"raw": {"language": "json"}}}
    item = {"name": name, "request": req}
    if tests:
        item["event"] = [{"listen": "test", "script": {"type": "text/javascript", "exec": tests}}]
    return item


def build() -> dict:
    service = [
        request("Health", "GET", "/health", "Liveness check and the list of exported models.",
                tests=STATUS_TEST),
        request("List models", "GET", "/models",
                "Every model with its lab, endpoint, whether it is exported/loaded, and its "
                "accuracy and macro-F1 on the shared test split.", tests=STATUS_TEST),
        request("Compare all models", "POST", "/compare",
                "Every exported model on the same issue. LLM strategies are skipped.",
                body=EXAMPLE_ISSUE, tests=STATUS_TEST),
        request("Compare all models, with LLMs", "POST", "/compare",
                "Same, plus the 4 LLM strategies (a few seconds each).", body=EXAMPLE_ISSUE,
                query=[{"key": "include_llm", "value": "true"}], tests=STATUS_TEST),
    ]

    labs: dict[int, list[dict]] = {}
    for name in ALL_MODELS:
        lab, title, desc = MODEL_INFO[name]
        labs.setdefault(lab, []).append(
            request(f"{title}", "POST", f"/predict/{name}",
                    f"{desc}\n\nReturns 503 if the model was not exported "
                    f"(`jira-nlp export --models {name}`).",
                    body=EXAMPLE_ISSUE, tests=PREDICT_TEST))

    examples = [request(label, "POST", "/compare",
                        "All exported models on this issue.", body=body, tests=STATUS_TEST)
                for label, body in EXAMPLES.items()]

    return {
        "info": {
            "name": "JIRA component classifier",
            "description": ("Demo API for jira-component-nlp. Start the server with "
                            "`jira-nlp serve` (after `jira-nlp export`). Change the `baseUrl` "
                            "collection variable if the server runs on another host or port.\n\n"
                            "Body: `summary` (required), `description` (optional, JIRA markup "
                            "allowed), `top_k` (1-15, default 3)."),
            "schema": "https://schema.getpostman.com/json/collection/v2.1.0/collection.json",
        },
        "variable": [{"key": "baseUrl", "value": "http://localhost:8000", "type": "string"}],
        "item": (
            [{"name": "Service", "item": service}]
            + [{"name": f"Lab {lab}", "item": items} for lab, items in sorted(labs.items())]
            + [{"name": "Example issues", "item": examples}]
        ),
    }


if __name__ == "__main__":
    OUT.write_text(json.dumps(build(), indent=2, ensure_ascii=False) + "\n")
    print("wrote", OUT.relative_to(ROOT))
