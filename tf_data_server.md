# tf data service
1、一个dispatch server协调多个worker server，实现分布式dataset；dispatcher server负责向各worker server分发task，worker server周期性向dispatcher server发送心跳，通过心跳机制，实现新task的添加和过期task的删除；
2、Dataset server不与具体的dataset绑定，可以通过注册的形式，处理不同的dataset；
3、关于dataset注册：tf2通过graph的形式构建dataset，将对应graphdef的哈希值作为此dataset的指纹；注册时，会存储此dataset的id和指纹；
（1）dataset注册的作用：可以直接从graphdef恢复dataset，不用重新构图；运行过程中增加workder节点，可以直接构建和共享dataset；
（2）	
4、distributed_epoch容错测试，分别测试三种情况：dispatcher server重启、worker server重启和client重启，结果分别如下：
（1）dispatcher server重启：dataset如果没有迭代完毕，则重新开始迭代；如果迭代完毕，则保持迭代完毕状态；因为dispatcher server记录了split provider迭代完毕的状态；
（2）worker server重启（需固定worker server port）：从断点开始，丢掉部分element（为buffer中数据？）后开始迭代；
（3）client重启：从断点开始，丢掉部分element（为buffer中数据？）后开始迭代；
5、存在多个worker server时，element的输出顺序不固定；
6、存在2种模式（processing_mode）：distributed_epoch和parallel_epochs。distributed_epoch通过split provider将dataset进行划分，放在各worker上进行迭代；


