# AscendEp 仓库协作规则

本文件是 `Ronald1995/AscendEp` 的仓库级 agent 协作约定。与用户级 `~/.dsh/AGENTS.md`
冲突时，署名与验证策略以用户级为准，worktree 与推送流程以本文件为准。

## 1. 每个任务都用独立 worktree，不在主工作区改代码

```sh
git fetch origin
git worktree add ../AscendEp-<task> -b <topic>/<task> origin/main
```

- `<task>` 用简短英文短横线命名，例如 `AscendEp-agents-md`、`AscendEp-fix-deps`。
- 分支名用 `<topic>/<task>`，例如 `docs/agents-md`、`fix/dependency-steps`。
- 改动、验证、合并进 `main` 并推送完成后，立刻清理 worktree：

```sh
git worktree remove ../AscendEp-<task>
git worktree prune
```

- 主工作区 `AscendEp/` 只负责同步、合并、推送和跑检查，不要在里面留下未提交的改动。
- 不生成 `.patch` / `.diff` 交付物，改动直接落在 worktree 的分支里。

## 2. 提交前先把 `origin/main` 合进来

```sh
git fetch origin
git merge origin/main
```

- 只用 `merge`，不用 `rebase`，不改写已经推送过的提交。
- 冲突在自己分支里解决；解决后重跑受影响的检查再提交。

## 3. 直接推 `origin main`，禁止 force push

```sh
git push origin main
```

- 禁止 `git push --force`、`--force-with-lease`、`git push origin +main`。
- 禁止 `git commit --amend` 已推送的提交，禁止 `git rebase` 已推送的历史。
- 推送被拒（non-fast-forward）时退回第 2 步：`git fetch origin && git merge origin/main`
  后重推，不要用 force 覆盖远端。

## 4. 每次推 GitHub，同时推一份到 GitCode

GitCode 仓库 `Ronald1995/AscendEp` 是 GitHub 的镜像出口，供访问不了 github.com 的机器拉取。
每次 `git push origin` 之后必须紧接着推同一份提交过去：

```sh
git push origin main
git push gitcode main
```

`gitcode` 远端用 SSH 443（国内网络可直连，不依赖 22 端口）：

```sh
git remote add gitcode ssh://git@ssh.gitcode.com:443/Ronald1995/AscendEp.git
```

- 用 HTTPS + 个人访问令牌也可以，但 `https://gitcode.com` 不能用密码：
  `https://<用户名>:<token>@gitcode.com/Ronald1995/AscendEp.git`。
- 推送后核对两边 `main` 指向同一个提交，不一致就重推：

```sh
git ls-remote origin main
git ls-remote gitcode main
```

- 有 tag 时一并推送：`git push gitcode --tags`。
- GitCode 一侧只作为只读镜像出口，不在上面开分支、不提交、不提 PR。
- **不要给 GitCode 仓库配置 Pull 镜像**：一旦配置，仓库在 GitCode 侧变成只读镜像仓，
  `git push` 会被拒绝（`403 ... This operation is not allowed because the repository is an image repository`），
  自动同步和 agent 推送无法共存。GitHub → GitCode 的同步只走本节的手工/agent 推送。

## 5. 远程机器（访问不了 GitHub）取代码

```sh
git clone https://gitcode.com/Ronald1995/AscendEp.git

# 已有工作区
git remote add gitcode https://gitcode.com/Ronald1995/AscendEp.git
git fetch gitcode --prune --tags
git checkout -B main gitcode/main
```

- 远程机器只从 GitCode 拉，不重试 github.com。
- 依赖里写死 GitHub URL 时用**局部**改写，不要全局把 `github.com` 改写成 `gitcode.com`
  （`gh_mirrors` 的路径映射不统一，很多仓库没有镜像）：

```sh
git config --global url."https://gitcode.com/gh_mirrors/vl/vllm-ascend.git".insteadOf \
                   "https://github.com/vllm-project/vllm-ascend.git"
```

## 6. 提交信息

- 写清改了什么、为什么改、怎么验证；与现有提交风格保持一致。
- 必须带 `Signed-off-by:`，不带任何 AI 署名（`Co-authored-by` / `Generated-by` 等）。
