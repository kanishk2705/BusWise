"""Raise a data-collection alert as a GitHub issue (GitHub then emails / pushes it to the repo owner).

Usage: python scripts/alert.py "<title>" "<body>"
If an open alert with the same title exists, a comment is added instead of a new issue.
Never fails the calling job: alerting problems are printed and ignored.
"""
import json
import os
import subprocess
import sys

LABEL = "data-alert"


def gh(*args):
    return subprocess.run(["gh", *args], capture_output=True, text=True)


def repo():
    r = os.environ.get("GH_REPO") or os.environ.get("GITHUB_REPOSITORY")
    if r:
        return r
    out = gh("repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner").stdout.strip()
    return out or "kanishk2705/BusWise"


def open_alerts(rp):
    r = gh("api", f"repos/{rp}/issues?labels={LABEL}&state=open&per_page=100")
    try:
        return [i for i in json.loads(r.stdout or "[]") if "pull_request" not in i]
    except json.JSONDecodeError:
        return []


def alert(title, body):
    rp = repo()
    gh("api", f"repos/{rp}/labels", "-f", f"name={LABEL}", "-f", "color=D93F0B",
       "-f", "description=Automatic BusWise data-collection alert")  # fails harmlessly if it exists
    for issue in open_alerts(rp):
        if issue["title"] == title:
            out = gh("api", f"repos/{rp}/issues/{issue['number']}/comments", "-f", f"body={body}")
            print(f"alert: commented on #{issue['number']}", out.stderr.strip())
            return
    out = gh("api", f"repos/{rp}/issues", "-f", f"title={title}", "-f", f"body={body}",
             "-f", f"labels[]={LABEL}", "-q", ".html_url")
    print("alert: created", out.stdout.strip(), out.stderr.strip())


def resolve(title, body):
    """Close an open alert with this title (used when data flows again)."""
    rp = repo()
    for issue in open_alerts(rp):
        if issue["title"] == title:
            gh("api", f"repos/{rp}/issues/{issue['number']}/comments", "-f", f"body={body}")
            gh("api", "-X", "PATCH", f"repos/{rp}/issues/{issue['number']}", "-f", "state=closed")
            print(f"alert: closed #{issue['number']}")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit("usage: alert.py <title> <body>")
    try:
        alert(sys.argv[1], sys.argv[2])
    except Exception as exc:  # alerting must never break collection
        print(f"alert failed: {exc}")
