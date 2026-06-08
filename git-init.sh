#!/bin/bash

# 1. Ensure you are in the root directory
cd ~/PycharmProjects/texas-aon-monitor

# 2. Initialize Git
git init

# 3. Add all files (respecting the .gitignore)
git add .

# 4. Make the initial commit
git commit -m "Phase 1: first runnable prediction model"

# 5. Rename the default branch to 'main' (GitHub standard)
git branch -M main

# 6. Add your GitHub repository as the remote origin
git remote add origin git@github.com:operithm/texas-aon-monitor.git

# 7. Push to GitHub!
git push -u origin main