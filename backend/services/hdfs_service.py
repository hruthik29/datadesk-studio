import time
import uuid
import subprocess
from pathlib import Path, PurePosixPath
import logging

logger = logging.getLogger(__name__)

def ensure_hdfs_ready():
    """Forces HDFS NameNode out of Safe Mode if it's currently active."""
    safemode_cmd = [
        "docker", "exec", 
        "hadoop-namenode", 
        "hdfs", "dfsadmin", "-safemode", "leave"
    ]
    try:
        res = subprocess.run(safemode_cmd, capture_output=True, text=True, check=False)
        logger.info("HDFS Safe Mode check: %s", res.stdout.strip())
    except Exception as e:
        logger.warning("Could not execute safemode leave command: %s", e)

def hdfsAction(file_path: Path, actiontype: str = "put", hdfs_path: str = None) -> str:
    """
    Executes HDFS file transfer operations (put/get) using standard CLI subcommands.

    Parameters:
        file_path (Path): Local path to the source or target file.
        actiontype (str): Operation to perform ('put' or 'get'). Defaults to 'put'.
        hdfs_path (str): Target path in HDFS. Defaults to root + file_path.name.

    Returns:
        str: The resolve HDFS path used during the operation.
    """
    if file_path is None:
        raise ValueError("file_path cannot be None")
        
    if actiontype not in ["put", "get"]:
        raise ValueError(f"Unsupported actiontype: '{actiontype}'. Must be 'put' or 'get'.")
    
    file_path = Path(file_path)
    # 1. Safely handle default HDFS destination path
    if hdfs_path is None:
        # Use only the filename (not the full local host path)
        base_name = file_path.name
        # Use PurePosixPath to guarantee single leading slash '/'
        clean_base = PurePosixPath("/", base_name)
    else:
        # Normalize custom hdfs_path (strips extra leading slashes)
        clean_base = PurePosixPath("/", str(hdfs_path).lstrip("/"))
    # 2. Append timestamp and unique suffix
    timestamp = int(time.time())
    random_suffix = f"_{uuid.uuid4().hex[:32]}_{timestamp}.stem"

    # Convert to string path for HDFS client
    final_hdfs_path = str(clean_base) + random_suffix
    logger.info("HDFS path: %s", final_hdfs_path)

    # Ensure NameNode is not stuck in Safe Mode
    ensure_hdfs_ready()

    # =========================================================================
    # STUDENT TODO: Complete the HDFS file operation logic below.
    # -------------------------------------------------------------------------
    # Requirements:
    # 1. Check `actiontype`:
    #    - If "put": Upload `file_path` (local) to `hdfs_path` (HDFS)
    #    - If "get": Download `hdfs_path` (HDFS) to `file_path` (local)
    #    - Otherwise: Raise a ValueError for unsupported action types.
    # 2. Execute the corresponding HDFS command via `subprocess.run()`.
    #    Example CLI equivalent: 
    #              `hdfs dfs -mkdir <hdfs_path>`
    #              `hdfs dfs -put <local_path> <hdfs_path>`
    # 3. Use `check=True` in subprocess.run to ensure process errors raise a 
    #    CalledProcessError if the HDFS command fails.
    # =========================================================================

    # cmd1 = [
    #     "docker", "exec", 
    #     "hadoop-namenode", 
    #     "hdfs", "dfs", "-mkdir", 
    #     final_hdfs_path
    # ]

    # cmd2 = [
    #     "docker", "exec", 
    #     "hadoop-namenode", 
    #     "hdfs", "dfs", f"-{actiontype}", 
    #     str(file_path), 
    #     final_hdfs_path
    # ]

    # try:
    #     # Run command and check for non-zero exit codes
    #     subprocess.run(cmd1, check=True, capture_output=True, text=True)
    #     logger.info("HDFS directory created: %s", final_hdfs_path)

    #     subprocess.run(cmd2, check=True, capture_output=True, text=True)
    #     logger.info("HDFS %s completed: %s -> %s", actiontype, file_path, final_hdfs_path)
    #     return final_hdfs_path
    # except subprocess.CalledProcessError as e:
    #     logger.error("HDFS Action Failed with output:\nSTDOUT: %s\nSTDERR: %s", e.stdout, e.stderr)
    #     raise e

    
    command = [
        "docker", "exec", "hadoop-namenode",
        "sh", "-c",
        f"hdfs dfs -mkdir -p {final_hdfs_path} && hdfs dfs -{actiontype} {str(file_path)} {final_hdfs_path}/"
    ]

    try:
        # Run command and check for non-zero exit codes
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            check=True
        )
        logger.info("HDFS %s completed: %s -> %s", actiontype, file_path, final_hdfs_path)
        return final_hdfs_path
    except subprocess.CalledProcessError as e:
        logger.error("HDFS Action Failed with output:\nSTDOUT: %s\nSTDERR: %s", e.stdout, e.stderr)
        raise e
    
# # Connect to Hadoop NameNode service name over the internal Docker network
# client = InsecureClient('http://hadoop-namenode:9870', user='root')

# def hdfsAction(
#     file_path: Path, actiontype: str = "put", hdfs_path: str = None
# ) -> str:
#     # Ensure file_path is a Path object
#     file_path = Path(file_path)
#     # 1. Safely handle default HDFS destination path
#     if hdfs_path is None:
#         # Use only the filename (not the full local host path)
#         base_name = file_path
#         # Use PurePosixPath to guarantee single leading slash '/'
#         clean_base = PurePosixPath("/", base_name)
#     else:
#         # Normalize custom hdfs_path (strips extra leading slashes)
#         clean_base = PurePosixPath("/", str(hdfs_path).lstrip("/"))
#     # 2. Append timestamp and unique suffix
#     timestamp = int(time.time())
#     random_suffix = f"_{uuid.uuid4().hex[:32]}_{timestamp}.stem"

#     # Convert to string path for HDFS client
#     final_hdfs_path = str(clean_base) + random_suffix
#     logger.info("HDFS path: %s", final_hdfs_path)

#     # 3. Execute HDFS WebHDFS API action
#     if actiontype == "put":
#         client.upload(final_hdfs_path, str(file_path), overwrite=True)
#     elif actiontype == "get":
#         client.download(final_hdfs_path, str(file_path), overwrite=True)
#     else:
#         raise ValueError(f"Unsupported action: {actiontype}")

#     logger.info(f"HDFS {actiontype} executed successfully on {final_hdfs_path}")

#     return final_hdfs_path