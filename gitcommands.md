# complete workflow

## hard reset to sync with remote (github) main:

```bash
git fetch origin
git checkout main
git reset --hard origin/main
```

---

## **Future workflow for new features:**

### 1. Always start fresh from updated main
```bash
# Make sure they're on main
git checkout main

# Get latest from GitHub
git pull origin main
```

### 2. Create a new branch for their work
```bash
git checkout -b new-feature-name
```

### 3. Make changes and commit
```bash
# Make code changes...

# Stage and commit
git add .
git commit -m "Description of changes"
```

### 4. Push their branch to GitHub
```bash
git push origin new-feature-name
```

### 5. Merge with remote main branch
- They can create a Pull Request on GitHub, OR
- Just tell you "Hey, check out my `new-feature-name` branch"

---

## **Then you test it:**

```bash
git fetch origin
git checkout new-feature-name
# Test the code...
```

If good, merge to main:
```bash
git checkout main
git merge new-feature-name
git push origin main
```

---

## **Then they update their main again:**

```bash
git checkout main
git pull origin main
```

---

## **Clean cycle:**

```
Collaborator:
1. Update main: git pull origin main
2. New branch: git checkout -b feature
3. Work & commit: git commit -m "..."
4. Push branch: git push origin feature

You:
5. Get & test: git checkout feature
6. Merge if good: git merge feature → push to main

Collaborator:
7. Update main: git pull origin main
8. Repeat from step 1 for next feature
```

---

## **Key rules \:**

✅ Always create a new branch for new work  
✅ Never work directly on `main`  
✅ Always `git pull origin main` before creating a new branch  
✅ Push their branch to GitHub for you to review  

This keeps `main` stable and makes collaboration smooth! 🎯


## You can push your local branch directly to the remote, and Git will create the remote branch on GitHub automatically

If your local branch exists, just push it with the -u flag:
```bash
# First, make sure you're on the correct branch
git checkout hybrid-feature

### Then push it (this creates the remote branch automatically)
git push -u origin hybrid-feature
```

The `-u` (or `--set-upstream`) flag sets up tracking so future pushes/pulls on this branch will automatically use `origin/hybrid-feature`.

### After the first push
Once you've used `-u` the first time, you can just use:
```bash
git push
```
