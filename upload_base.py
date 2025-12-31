import const
import subprocess
import hdfs_cmd

base_path = "hdfs://haruna/home/byte_flow_app_rag"
handler_path = base_path + "/base/" + const.model_name
model_dir = handler_path + "/model"


def main():
    # 先创建目录
    cmds = []
    cmds.append(hdfs_cmd.hdfs_mkdir_cmd(model_dir))
    # 再传文件
    for fileName in const.upload_base_files:
        cmds.append(hdfs_cmd.hdfs_put_cmd(fileName, handler_path))
    for cmd in cmds:
        code = subprocess.call(cmd, shell=True)
        status = "success"
        if code != 0:
            status = "fail"
        print("[hdfs cmd] [{}] [{}]!!!!".format(cmd, status))


if __name__ == "__main__":
    main()