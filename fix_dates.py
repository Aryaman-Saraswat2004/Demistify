import subprocess

# Get all commits in reverse order (oldest first)
result = subprocess.run(["git", "log", "--format=%H %at", "--reverse"], capture_output=True, text=True)
commits = result.stdout.strip().split("\n")

for line in commits:
    if not line: continue
    commit_hash, timestamp = line.split(" ")
    # Add 1 year (365 days = 31536000 seconds)
    new_timestamp = int(timestamp) + 31536000
    new_date_str = f"@{new_timestamp} +0000"
    
    print(f"Updating {commit_hash} to {new_date_str}")
