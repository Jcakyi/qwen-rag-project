1.创建.env 文件
在.env 文件填写 DASHSCOPE_API_KEY = your_api-key
               RERANK_MODEL=qwen3-rerank
               TOP_K_RERANK=4

2.使用anaconda创建并切换到虚拟环境  conda create -m qwen-rag-project python=3.11
conda activate qwen-rag-project

3.下载第三方库到虚拟环境 pip install -r requirements.txt 或者 pip install -i https://mirrors.aliyun.com/pypi/simple/ -r requirements.txt

4.导入知识库文档
将data/documents/文件夹的文本内容向量化并存入chroma数据库
python ingest.py

5.运行无rerank模型的脚本
python rag_without_rerank.py

6.运行有rerank模型的脚本
python rag_with_rerank.py
