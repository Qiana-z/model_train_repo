import subprocess
import const


def hdfs_get_cmd(hdfs_path: str, local_path: str) -> str:
    return 'hdfs dfs -get {} {}'.format(hdfs_path, local_path)


def hdfs_rm_cmd(hdfs_path: str,) -> str:
    return 'hdfs dfs -rm -r {}'.format(hdfs_path)


def hdfs_mkdir_cmd(hdfs_path: str) -> str:
    return 'hdfs dfs -mkdir -p {}'.format(hdfs_path)


def hdfs_put_cmd(local_path, hdfs_path: str) -> str:
    return 'hdfs dfs -put -f {} {}'.format(local_path, hdfs_path)


def hdfs_mv_cmd(old_hdfs_path, new_hdfs_path: str) -> str:
    return 'hdfs dfs -mv {} {}'.format(old_hdfs_path, new_hdfs_path)


def execute_cmd(cmd: str) -> str:
    code = subprocess.call(cmd, shell=True)
    status = "success"
    if code != 0:
        status = "fail"
    print("[execute_cmd]{} | {}!!!".format(cmd, status))
    return status


def download_dataset(hdfs_path: str, local_path: str):
    cmd = hdfs_get_cmd(hdfs_path, local_path)
    execute_cmd(cmd)


def upload_model(output_dir: str, hdfs_path: str):
    # 确保以 / 结尾
    hdfs_model_path = hdfs_path
    if not hdfs_model_path.endswith("/"):
        hdfs_model_path = hdfs_model_path + "/"

    # 先清空目录
    cmds = []
    cmds.append(hdfs_mkdir_cmd(hdfs_model_path + output_dir))
    cmds.append(hdfs_rm_cmd(hdfs_model_path))
    cmds.append(hdfs_mkdir_cmd(hdfs_model_path + output_dir))

    # 再上传文件
    arr = ["handler.py", "const.py", "model_conf.prototxt", "requirements.txt", output_dir]
    for fileName in arr:
        cmds.append(hdfs_put_cmd(fileName, hdfs_path))

    # 模型文件的目录改名字
    cmds.append(hdfs_mv_cmd(hdfs_model_path + output_dir, hdfs_model_path + const.model_dir))

    # 执行
    for cmd in cmds:
        execute_cmd(cmd)
