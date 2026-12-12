# Agent instructions

## Git safety

The main checkout (the primary working tree, not a linked `git worktree`) is shared. It may hold uncommitted work from the user or from other agents.

- **NEVER change what the main checkout has checked out.** No `git checkout <branch|commit>`, `git switch`, or `git checkout -b` there. If you need another branch or an older commit, use a separate `git worktree`.
- **NEVER roll back git state.** No `git reset`, `git revert`, `git rebase`, `git commit --amend`, branch deletion, or force-push.
- **NEVER discard or hide uncommitted work.** No `git restore`, `git checkout -- <path>`, `git clean`, `git stash`, or `git rm`. This includes changes and untracked files you don't recognise: leave them alone.
- To look at or compare old versions, use read-only commands: `git show <commit>:<path>`, `git diff`, `git log`.
- To undo your own edit, edit the file again by hand. Don't restore it through git.

The only exception is when the user explicitly asks for that specific operation. Permission for one operation does not carry over to the next. If you think one of these is needed, stop and ask.
