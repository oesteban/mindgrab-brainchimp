# Login
Follow the official documentation: https://docs.isc-vs.ch/using/connect/

# Partition
## Get partition's info
Run: `sinfo -s`

## Expected results
| PARTITION | AVAIL | TIMELIMIT  | NODES(A/I/O/T) | NODELIST |
|-----------|-------|------------|----------------|----------|
| gpu*      | up    | 1-00:00:00 | 0/9/1/10       | gpu[0-9] |

- `gpu*` is the default partition
- Max job duration: **24h**
- Nodes: A = allocated, I = idle, O = other, T = total

# Job Output
- Files
    - `output.txt`: Standard output (stdout)
    - `error.txt`: Errors (stderr)

- Example
    - See: [scripts/carnaval_check.sh](../scripts/carnaval_check.sh)
    - Submit with: `sbatch scripts/carnaval_check.sh`

# Copying Files (with VS Code)
Use VS Code with **two windows**:
- one opened on the **local repo** (on your machine);
    - it works with a Finder window too.
- one connected to the **remote host** (Remote-SSH) with the repo on the server.

**Local → Host:**
- Select the files in the local window → copy, then paste in the remote window's explorer.

**Host → Local:**
- In the remote window, **right-click** the file/folder → **Download** → choose the destination on your machine.
