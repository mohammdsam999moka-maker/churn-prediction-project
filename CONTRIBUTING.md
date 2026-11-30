# How we work on GitHub

1. Nobody pushes to `main`. Everybody works on their **own branch**.
2. One owner per file. If you need to change someone else file, open a pull request and let the owner review it.
3. Every member makes **at least one pull request**, and another member reviews and merges it.
4. Commit small and often, with clear messages (e.g. `Add missing-value report`).
5. Before the deadline: check that all 6 members have commits and one merged pull request.

## Step by step (each member)
```bash
# one time
git clone <REPO_URL>
cd churn-prediction-project
git config user.name "Your Name"
git config user.email "your-github-email@example.com"
git checkout -b your-branch-name        # e.g. maram

# every working session
git pull origin main                    # get the latest team work
git add .
git commit -m "Describe what you did"
git push -u origin your-branch-name

# when your part is ready
# open GitHub -> "Compare & pull request" -> ask a teammate to review -> Merge
```
