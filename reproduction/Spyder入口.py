# -*- coding: utf-8 -*-
"""F5启动完整275重建。只需原始CSV、随包冻结资产及两个已安装环境。"""
from pathlib import Path
import os
import subprocess
import sys

HERE=Path(__file__).resolve().parent

# 修改这四处即可。原始文件结构：原始目录/train/和原始目录/test/。
RAW_DIRECTORY=Path(r'C:\spyder\zind')
OUTPUT_DIRECTORY=HERE/'work'
FEATURE_PYTHON=Path(r'C:\Users\86158\anaconda3\python.exe')
NEURAL_PYTHON=Path(r'C:\Users\86158\anaconda3\envs\calculate\python.exe')

if __name__=='__main__':
    command=[str(FEATURE_PYTHON),'-X','utf8','-u',str(HERE/'rebuild275.py'),
        '--raw',str(RAW_DIRECTORY),'--work',str(OUTPUT_DIRECTORY),
        '--feature-python',str(FEATURE_PYTHON),'--neural-python',str(NEURAL_PYTHON)]
    environment=dict(os.environ,PYTHONIOENCODING='utf-8');environment.pop('PYTHONPATH',None)
    process=subprocess.Popen(command,cwd=HERE,env=environment,stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',
        creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    for line in process.stdout:print(line,end='',flush=True)
    if process.wait():raise RuntimeError('构建未完成，请查看上方具体错误和pipeline日志；修正后可F5续跑。')
    print('\n全部输入索引：',OUTPUT_DIRECTORY/'complete275_inputs/input_catalog.json')
