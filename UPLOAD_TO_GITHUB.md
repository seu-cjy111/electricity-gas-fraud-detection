# 上传步骤

1. 新建你自己的GitHub仓库，把本源码包解压后的目录内容上传，使README.md位于仓库根目录。
2. 按`CITATION_METADATA.json`补齐作者、仓库地址和许可证信息。数据许可采用你实际取得的授权条款，代码许可单独填写。保留第三方TabM许可证。
3. 创建一个Release，例如版本标签`v275-reproduction-1`。把`X.xlsx`、`y.xlsx`、`y.csv`、`feature_dictionary_1636.csv`和`v275_frozen_models.zip`作为Release附件上传。
4. 如同时公开260列补充文件，再附`v275_engineered_260.csv`和`feature_dictionary_260.csv`；README要保持其为统计部分的说明。
5. 将README中的数据下载说明换成该Release的真实链接。先检查下载、解压权重和读取第一批数据都正常，再在论文中引用实际仓库和版本。

源码包中的模板只有表头、格式和字段说明，不包含已保存的客户特征值；真实X/y放Release。请不要把工作缓存误当作发布文件。

GitHub普通仓库与Release附件有不同的大小限制，官方说明：[large files](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)；[releases](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。
