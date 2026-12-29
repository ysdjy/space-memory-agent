# 空间记忆智能体(space_memory_agent)

让一个现场的设备共同记住「每样东西是什么、在哪、现在什么状态」,并能回答人的提问。

- `sma/memory.py`   空间记忆本身:物品表 + 变化流水账。谁看到的都往同一份里记。
- `sma/fixed.py`    固定相机一路:第一次看请大模型盘点并框出来,用「东西立在地面上」算位置;之后每拍只比画面哪里变了,变了才把那一小块的前后对比交给大模型判断(新增 / 消失 / 被挡住)。
- `sma/mobile.py`   移动设备一路(机器狗等):边走边把雷达/深度圈出的块攒成整片,同一处看到几次才请大模型起名;记住的东西只核对还在不在。
- `sma/agent.py`    智能体:问答、给移动设备派活(盲区、没把握的东西)。
- `sma/llm.py`      大模型接口:兼容 OpenAI chat/completions 的服务都能接,改 `config.yaml` 即可换模型。
- `sim/`            大厅仿真测试:`place_cams.py` 相机选址、`coverage.py` 盲区、`stage1_run.py` 只有相机(离线画面)、`stage2_run.py` 只有狗、`stage3_run.py` 三段连测(狗 + 实时监控画面)。

运行(本机):`cd ~/space_memory_agent && OMP_NUM_THREADS=4 PYTHONNOUSERSITE=1 /var/tmp/brainary_dog/pk_env/bin/python -u sim/stage3_run.py`
依赖小巡开发副本 `/var/tmp/brainary_dog/xx_percept`(仿真、圈块器)和 `~/xiaoxun_percept_video/render_hall.html`(三维渲染页)。
