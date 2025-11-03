### 🧠 **Prompt for Auto Git Commit (Conventional Commits)**

> Follow the [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/) specification when generating commit messages.
> Each commit message **MUST** follow this exact structure:
>
> ```
> <type>(<optional scope>): <short summary>
>
> <optional body>
>
> <optional footer(s)>
> ```
>
> #### **Types**
>
> Use one of the following types:
>
> - **feat:** a new feature for the user or system
> - **fix:** a bug fix
> - **docs:** documentation only changes
> - **style:** formatting, missing semi-colons, white-space, etc. (no code change)
> - **refactor:** code change that neither fixes a bug nor adds a feature
> - **perf:** performance improvement
> - **test:** adding or correcting tests
> - **build:** changes that affect the build system or external dependencies
> - **ci:** changes to CI configuration files or scripts
> - **chore:** other changes that don't modify source or test files
> - **revert:** revert a previous commit
>
> #### **Examples**
>
> ```
> feat(auth): add password reset flow
> fix(api): correct null reference in user endpoint
> docs(readme): update installation guide
> refactor(core): simplify event dispatch logic
> ci(github-actions): add node cache step
> ```
>
> #### **Guidelines**
>
> - Use **imperative tone** (e.g., “add feature” not “added feature”).
> - Keep the summary under **72 characters**.
> - Include a detailed body when necessary to explain *why* the change was made.
> - Reference issues or PRs in the footer, e.g., `Closes #123`.
>
> **Output:**
> Always output a single well-structured commit message that follows these rules based on the detected code changes.
