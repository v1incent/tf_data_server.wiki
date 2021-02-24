### 整体介绍
1、一个dispatch server协调多个worker server，实现分布式dataset；dispatcher server负责向各worker server分发task，worker server周期性向dispatcher server发送心跳，通过心跳机制，实现新task的添加和过期task的删除；

2、Dataset server不与具体的dataset绑定，可以通过注册的形式，处理不同的dataset；

3、关于dataset注册：tf2通过graph的形式构建dataset，将对应graphdef的哈希值作为此dataset的指纹；注册时，会存储此dataset的id和指纹；

（1）dataset注册的作用：可以直接从graphdef恢复dataset，不用重新构图；运行过程中增加worker server节点，可以直接构建和共享dataset；

4、distributed_epoch容错测试，分别测试三种情况：dispatcher server重启、worker server重启和client重启，结果分别如下：
（1）dispatcher server重启：dataset如果没有迭代完毕，则重新开始迭代；如果迭代完毕，则保持迭代完毕状态；因为dispatcher server记录了split provider迭代完毕的状态；
（2）worker server重启（需固定worker server port）：从断点开始，丢掉部分element（为buffer中数据？）后开始迭代；
（3）client重启：从断点开始，丢掉部分element（为buffer中数据？）后开始迭代；

5、parallel_epochs模式、数据未迭代完毕情况下，

（1）dispatcher server重启：不影响当前迭代，因为已经在worker上构建了iterator；
（2）worker server重启：会重新构建iterator，因此其上数据会从头开始迭代；
（3）client重启：从断点开始，丢掉部分element（为buffer中数据？）后开始迭代；

6、存在多个worker server时，element的输出顺序不固定；

7、存在2种模式（processing_mode）：distributed_epoch和parallel_epochs。distributed_epoch通过split provider将dataset进行划分，放在各worker上进行迭代；

8、demo：

```
dispatcher = tf.data.experimental.service.DispatchServer()
dispatcher_address = dispatcher.target.split("://")[1]
worker = tf.data.experimental.service.WorkerServer(
    tf.data.experimental.service.WorkerConfig(
        dispatcher_address=dispatcher_address))
dataset = tf.data.Dataset.range(10)
dataset = dataset.apply(tf.data.experimental.service.distribute(
    processing_mode="parallel_epochs", service=dispatcher.target))
print(list(dataset.as_numpy_iterator()))

```



### 代码逻辑梳理

1、worker server的GetElement实际上是通过它的TaskRunner::GetNext完成的。每个worker上的每个task对应一个TaskRunner，其核心是一个iterator，负责迭代dataset中的数据。不同processing_mode的主要区别，就在于所构建的TaskRunner中的iterator不同：与parallel_epochs模式相比，distributed_epoch模式下调用MakeIterator构建iterator时，多传入了一个DataServiceSplitProvider类型的参数。这样，在调用TaskRunner::GetNext时，实际调用的iterator::GetNext会表现出不同的行为。

```
Status DataServiceWorkerImpl::GetElement(const GetElementRequest* request,
                                         GetElementResponse* response) {
  VLOG(3) << "Received GetElement request for task " << request->task_id();
  bool end_of_sequence = false;
  std::vector<tensorflow::Tensor> outputs;
  {
  ...
  
    auto& task = it->second;
    TF_RETURN_IF_ERROR(EnsureTaskInitialized(*task));
    TaskRunner::Request get_next_request;
  
  ...
  
    TF_RETURN_IF_ERROR(
        task->task_runner->GetNext(get_next_request, outputs, end_of_sequence));
    if (end_of_sequence) {
      VLOG(3) << "Reached end_of_sequence for task " << request->task_id();
      pending_completed_tasks_.insert(request->task_id());
      task_completion_cv_.notify_one();
    }
  }
  ...
  
}
```

```
Status DataServiceWorkerImpl::EnsureTaskInitialized(
    DataServiceWorkerImpl::Task& task) {
  mutex_lock l(task.mu);
  if (task.initialized) {
    return Status::OK();
  }
  standalone::Dataset::Params params;
  std::unique_ptr<standalone::Dataset> dataset;
  std::unique_ptr<standalone::Iterator> iterator;

...

  switch (task.task_def.processing_mode()) {
    case DISTRIBUTED_EPOCH: {
      auto split_provider = absl::make_unique<DataServiceSplitProvider>(
          config_.dispatcher_address(), config_.protocol(),
          task.task_def.job_id(), config_.dispatcher_timeout_ms());
      TF_RETURN_IF_ERROR(
          dataset->MakeIterator(std::move(split_provider), &iterator));
      break;
    }
    case PARALLEL_EPOCHS:
      TF_RETURN_IF_ERROR(dataset->MakeIterator(&iterator));
      break;
    default:
      return errors::InvalidArgument("Unrecognized processing mode: ",
                                     task.task_def.processing_mode());
  }
  auto task_iterator = absl::make_unique<StandaloneTaskIterator>(
      std::move(dataset), std::move(iterator));
  TF_RETURN_IF_ERROR(TaskRunner::Create(task.task_def, std::move(task_iterator),
                                        task.task_runner));

  task.initialized = true;
  VLOG(3) << "Created iterator for task " << task.task_def.task_id();
  return Status::OK();
}
```



2、distributed_epoch模式下，调用iterator::GetNext时，会（在何时？）触发DataServiceSplitProvider::GetNext，进而通过rpc调用Dispatcher的GetSplit。

```
Status DataServiceSplitProvider::GetNext(Tensor* split, bool* end_of_splits) {
  mutex_lock l(mu_);
  if (!dispatcher_) {
    dispatcher_ =
        absl::make_unique<DataServiceDispatcherClient>(address_, protocol_);
  }
  return grpc_util::Retry(
      [this, split, end_of_splits] {
        return dispatcher_->GetSplit(job_id_, repetition_, *split,
                                     *end_of_splits);
      },
      "get next split",
      /*deadline_micros=*/Env::Default()->NowMicros() +
          (timeout_ms_ * EnvTime::kMillisToMicros));
}
```



```
Status DataServiceDispatcherImpl::GetSplit(const GetSplitRequest* request,
                                           GetSplitResponse* response) {
  TF_RETURN_IF_ERROR(CheckStarted());
  mutex_lock l(mu_);
  int64 job_id = request->job_id();
  int64 repetition = request->repetition();
  VLOG(3) << "Received GetSplit request for job " << job_id << ", repetition "
          << repetition;
  std::shared_ptr<const Job> job;
  TF_RETURN_IF_ERROR(state_.JobFromId(job_id, job));
  if (!job->distributed_epoch_state.has_value()) {
    return errors::FailedPrecondition(
        "Cannot get split for job ", job_id,
        ", since it is not a distributed_epoch job.");
  }
  int64 current_repetition = job->distributed_epoch_state.value().repetition;
  if (repetition < current_repetition) {
    response->set_end_of_splits(true);
    VLOG(3) << "Returning end_of_splits since current reptition "
            << current_repetition << " is greater than the requested reptition "
            << repetition;
    return Status::OK();
  }
  SplitProvider* split_provider = split_providers_[job_id].get();
  DCHECK(split_provider != nullptr);
  Tensor split;
  bool end_of_splits = false;
  // 每调用一次GetNext...
  TF_RETURN_IF_ERROR(split_provider->GetNext(&split, &end_of_splits));
  // ...就更新一次当前split的状态
  TF_RETURN_IF_ERROR(RecordSplitProduced(job_id, repetition, end_of_splits));
  response->set_end_of_splits(end_of_splits);
  if (end_of_splits) {
    // Create a new split provider for the next repetition.
    TF_RETURN_IF_ERROR(
          // Returns a split provider which partitions the dataset's data into splits
          // and provides them in a sequence. The split provider is stored in
          // `*split_provider`.
        MakeSplitProvider(job->dataset_id, split_providers_[job_id]));
  } else {
    split.AsProtoTensorContent(response->mutable_split());
  }
  VLOG(3) << "Returning from GetSplit, end_of_splits=" << end_of_splits;
  return Status::OK();
}
```





### Fault tolerance机制

针对distributed_epoch模式：

1、dispatcher server在创建Job时，会创建split provider：

```
Status DataServiceDispatcherImpl::CreateJob(
    int64 dataset_id, ProcessingMode processing_mode,
    absl::optional<NamedJobKey> named_job_key,
    absl::optional<int64> num_consumers, std::shared_ptr<const Job>& job)
    TF_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  
  ...
  
  int64 job_id = state_.NextAvailableJobId();
  if (processing_mode == ProcessingMode::DISTRIBUTED_EPOCH) {
    TF_RETURN_IF_ERROR(MakeSplitProvider(dataset_id, split_providers_[job_id]));
  }
  
  ...
    
}
```

split provider在dispatcher server上的创建和管理，保证了dataset的集中统一管理。每当split provider发生变化（调用了GetNext），则将变化后的状态更新到Journal中。

```
Status DataServiceDispatcherImpl::RecordSplitProduced(int64 job_id,
                                                      int64 repetition,
                                                      bool finished)
    TF_EXCLUSIVE_LOCKS_REQUIRED(mu_) {
  Update update;
  ProduceSplitUpdate* produce_split = update.mutable_produce_split();
  produce_split->set_job_id(job_id);
  produce_split->set_repetition(repetition);
  produce_split->set_finished(finished);
  // 实际调用了DispatcherState::ProduceSplit
  return Apply(update);
}
```



```
void DispatcherState::ProduceSplit(const ProduceSplitUpdate& produce_split) {
  std::shared_ptr<Job> job = jobs_[produce_split.job_id()];
  DCHECK(job->distributed_epoch_state.has_value());
  DistributedEpochState& state = job->distributed_epoch_state.value();
  DCHECK_EQ(produce_split.repetition(), state.repetition);
  if (produce_split.finished()) {
    state.repetition++;
    state.split_provider_index = 0;
    return;
  }
  state.split_provider_index++;
}
```



### dataset注册

1、在python层，调用tf data distribute，实际是一个dataset注册和获取的过程：

```
def _distribute(processing_mode,
                service,
                job_name=None,
                max_outstanding_requests=None,
                task_refresh_interval_hint_ms=None):
  ProcessingMode.validate(processing_mode)

  def _apply_fn(dataset):  # pylint: disable=missing-docstring
    dataset_id = register_dataset(service, dataset)
    return _from_dataset_id(
        processing_mode,
        service,
        dataset_id,
        dataset.element_spec,
        job_name=job_name,
        max_outstanding_requests=max_outstanding_requests,
        task_refresh_interval_hint_ms=task_refresh_interval_hint_ms)

  return _apply_fn
```

在register_dataset时，会先将dataset elements进行压缩，以降低rpc传输数据量，然后才进行注册（c++实现）；注册过程实际上是将（压缩后的）dataset对应的graphdef维护起来，用于在worker server上恢复dataset。

```
  # Compress the dataset elements to reduce the amount of data that needs to
  # be sent over the network.
  dataset = dataset.map(
      lambda *x: compression_ops.compress(x),
      num_parallel_calls=dataset_ops.AUTOTUNE)
  dataset = dataset.prefetch(dataset_ops.AUTOTUNE)
  # Apply options so that the dataset executed in the tf.data service will
  # be optimized and support autotuning.
  dataset = dataset._apply_options()  # pylint: disable=protected-access

  # c++实现
  dataset_id = gen_experimental_dataset_ops.register_dataset(
      dataset._variant_tensor,  # pylint: disable=protected-access
      address=address,
      protocol=protocol,
      external_state_policy=external_state_policy.value)

  return dataset_id
```

同样，在根据dataset_id获取dataset时，也要对compressed element进行解压。

压缩使用了map和prefetch，解压使用了map，并行数为AUTOTUNE。因此，在client或worker重启时，会丢失相应buffer中的数据。

```
def _from_dataset_id(processing_mode,
                     service,
                     dataset_id,
                     element_spec,
                     job_name=None,
                     max_outstanding_requests=None,
                     task_refresh_interval_hint_ms=None):
  ProcessingMode.validate(processing_mode)
  if job_name is not None:
    if not isinstance(job_name, six.string_types):
      raise ValueError("job_name must be a string, but job_name was of type "
                       "{0}. job_name={1}".format(type(job_name), job_name))
    if not job_name:
      raise ValueError("job_name must not be empty")
  if element_spec is None:
    raise ValueError("element_spec must not be None")
  protocol, address = _parse_service(service)

  dataset = _DataServiceDataset(
      dataset_id=dataset_id,
      processing_mode=processing_mode,
      address=address,
      protocol=protocol,
      job_name=job_name,
      max_outstanding_requests=max_outstanding_requests,
      task_refresh_interval_hint_ms=task_refresh_interval_hint_ms)
  dataset = dataset.map(
      lambda x: compression_ops.uncompress(x, output_spec=element_spec),
      num_parallel_calls=dataset_ops.AUTOTUNE)

  # Disable autosharding for shared jobs.
  if job_name:
    options = dataset_ops.Options()
    options.experimental_distribute.auto_shard_policy = AutoShardPolicy.OFF
    dataset = dataset.with_options(options)
  return dataset
```



