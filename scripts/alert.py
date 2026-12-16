"""Raise a data-collection alert as a GitHub issue (GitHub then emails / pushes it to the repo owner).

Usage: python scripts/alert.py "<title>" "<body>"
If an open alert with the same title exists, a comment is added instead of a new issue.
Never fails the calling job: alerting problems are printed and ignored.
"""
import json
import subprocess
import sys

LABEL = "data-alert"


def gh(*args):
    return subprocess.run(["gh", *args], capture_output=True, text=True)


def alert(title, body):
    gh("label", "create", LABEL, "--color", "D93F0B",
       "--description", "Automatic BusWise data-collection alert", "--force")
    r = gh("issue", "list", "--label", LABEL, "--state", "open", "--json", "number,title", "--limit", "50")
    try:
        open_issues = json.loads(r.stdout or "[]")
    except json.JSONDecodeError:
        open_issues = []
    for issue in open_issues:
        if issue["title"] == title:
            out = gh("issue", "comment", str(issue["number"]), "--body", body)
            print(f"alert: commented on #{issue['number']}", out.stderr.strip())
            return
    out = gh("issue", "create", "--title", title, "--body", body, "--label", LABEL)
    print("alert: created", out.stdout.strip(), out.stderr.strip())


def resolve(title, body):
    """Close an open alert with this title (used when data flows again)."""
    r = gh("issue", "list", "--label", LABEL, "--state", "open", "--json", "number,title", "--limit", "50")
    try:
        open_issues = json.loads(r.stdout or "[]")
    except json.JSONDecodeError:
        open_issues = []
    for issue in open_issues:
        if issue["title"] == title:
            gh("issue", "close", str(issue["number"]), "--comment", body)
            print(f"alert: closed #{issue['number']}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: alert.py <title> <body>")
    try:
        alert(sys.argv[1], sys.argv[2])
    except Exception as exc:  # alerting must never break collection
        print(f"alert failed: {exc}")
