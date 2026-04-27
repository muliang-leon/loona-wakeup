# Loona 唤醒方案文档

本目录是 Loona 多模态同步唤醒的完整方案文档。按目的分组：

## 给使用者
- [../README.md](../README.md) — 一页式入门：装、跑、录样例、参数表、当前性能

## 给做架构 / 调优的人
- [DESIGN.md](DESIGN.md) — **方案总览**：问题定义、设计哲学、核心数据流、5 路触发的来由、演进历程、未来路线
- [ARCHITECTURE.md](ARCHITECTURE.md) — **唤醒门内部细节**：每条路径的判定公式、anti-FP 三层、状态字段、模块时序

## 给做集成 / 维护的人
- [MODULES.md](MODULES.md) — **模块手册**：`loona/*.py` 每个文件的职责、公开 API、关键参数
- [OPERATIONS.md](OPERATIONS.md) — **运营手册**：样例采集流程、目录约定、自测/调优工作流、常见故障排查

---

## 阅读顺序建议

| 角色 | 顺序 |
|---|---|
| 第一次接触 | README → DESIGN |
| 要改唤醒逻辑 | DESIGN → ARCHITECTURE → MODULES |
| 要扩展信号源（换 face/mouth/VAD） | MODULES → ARCHITECTURE |
| 要做日常调优 | OPERATIONS → ARCHITECTURE |
| 要把唤醒嵌入业务 | README §7 → MODULES（`WakeGate`/`EventBus`） |
