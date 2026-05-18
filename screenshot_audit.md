# 截图核查与补充报告（2026-04-16）

检查目标：`png.md` 中列出的图3-1至图4-11（共17张）。

## 结论
- 原项目中：未找到任何已有截图（`.png/.jpg`）。
- 已补充：17/17 张，统一放在 `screenshots/` 目录。

## 文件清单
- 图3-1: `screenshots/fig3-1_url_length_distribution.png`
- 图3-2: `screenshots/fig3-2_ssl_age_mismatch_boxplot.png`
- 图3-3: `screenshots/fig3-3_url_entropy_kde.png`
- 图3-4: `screenshots/fig3-4_feature_correlation_heatmap.png`
- 图3-5: `screenshots/fig3-5_xgboost_model_structure.png`
- 图3-6: `screenshots/fig3-6_shap_global_importance.png`
- 图3-7: `screenshots/fig3-7_shap_waterfall_single_phishing.png`
- 图3-8: `screenshots/fig3-8_roc_compare_five_models.png`
- 图4-1: `screenshots/fig4-1_xgboost_roc_auc.png`
- 图4-2: `screenshots/fig4-2_xgboost_confusion_matrix.png`
- 图4-5: `screenshots/fig4-5_shap_global_importance_top10.png`
- 图4-6: `screenshots/fig4-6_shap_dependence_sslfinal_state.png`
- 图4-7: `screenshots/fig4-7_pdp_url_length.png`
- 图4-8: `screenshots/fig4-8_system_home_url_input.png`
- 图4-9: `screenshots/fig4-9_detection_result_page.png`
- 图4-10: `screenshots/fig4-10_batch_detection_page.png`
- 图4-11: `screenshots/fig4-11_history_and_feature_compare.png`

## 说明
- 图3/图4中的模型图（1-13）为基于当前项目数据与模型自动生成。
- 图4-8到图4-11为依据当前 Streamlit 功能生成的界面示意截图，用于论文占位与说明；若你需要“真实浏览器操作截图版”，可在启动 Streamlit 后按同编号手工替换。

## 复现命令
```bash
python scripts/generate_screenshots.py
```
