//! Страница «Пайплайн»: детектор табака и четыре маски одного кадра.
//!
//! Сверху выбирается модель детектора, ниже пять этапов идут в один ряд:
//! исходный кадр, рамки модели, защитная область, HSV-маска и итоговая маска
//! сорняков. У каждого этапа свои настройки; они пересчитывают только этот
//! кадр и не перезапускают модель, кроме смены самой модели.

use std::sync::Arc;

use gpui::{
    Context, Div, ObjectFit, ParentElement, Rgba, SharedString, Stateful, Styled, Window, div, img,
    prelude::*, px,
};

use crate::app::{HsvChannel, PipelineLoad, VisualApp};
use crate::pages::scroll_area;
use crate::pipeline::PipelineSamples;
use crate::theme;
use crate::widgets::{self, ButtonKind};

pub fn pipeline_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let mut page = div().flex().flex_col().gap_3().flex_1().min_h_0();
    page = page.child(toolbar(app, cx));
    match &app.pipeline.load {
        PipelineLoad::Empty | PipelineLoad::Loading => {
            page = page.child(centered_card("Загружаю выборку датасета…"));
        }
        PipelineLoad::Failed(message) => {
            page = page.child(failed_card(message.clone(), cx));
        }
        PipelineLoad::Ready(samples) => {
            let mut scroll = scroll_area("pipeline-scroll");
            if let Some(message) = app.pipeline.stage_error.clone() {
                scroll = scroll.child(error_banner(message));
            }
            scroll = scroll.child(stages_row(app, samples, cx));
            page = page.child(scroll);
        }
    }
    page
}

/// Верхняя строка: модель детектора, её метрика и повторный запуск.
fn toolbar(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let has_model = app.pipeline.detector_model.is_some();
    let ready = matches!(app.pipeline.load, PipelineLoad::Ready(_));
    div()
        .flex()
        .items_end()
        .gap_3()
        .flex_wrap()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(model_select(app, cx))
        .child(model_summary(app))
        .child(div().flex_1())
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    widgets::button("Пересчитать", ButtonKind::Ghost, has_model && ready)
                        .id("pipeline-rerun")
                        .when(has_model && ready, |button| {
                            button.on_click(
                                cx.listener(|this, _, _, cx| this.rerun_pipeline_detection(cx)),
                            )
                        }),
                )
                .when(app.pipeline.stage_loading, |row| {
                    row.child(widgets::faint("считаю маски…"))
                }),
        )
}

fn model_select(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let models = app.pipeline_detector_models();
    let current = app.pipeline.detector_model.as_deref();
    let current_model = current.and_then(|id| models.iter().find(|model| model.id == id));
    let open = app.pipeline.detector_menu_open;
    let label = match current_model {
        Some(model) => model.id.clone(),
        None if models.is_empty() => "Нет обученных детекторов".to_string(),
        None => "Выберите модель".to_string(),
    };

    let mut trigger = div()
        .id("pipeline-model-select")
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .h(px(34.))
        .px_3()
        .rounded(px(8.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(if open {
            theme::accent()
        } else {
            theme::border()
        })
        .text_sm()
        .text_color(if current_model.is_some() {
            theme::text()
        } else {
            theme::muted()
        })
        .child(label)
        .child(
            div()
                .text_xs()
                .text_color(theme::faint())
                .child(if open { "▴" } else { "▾" }),
        );
    if !models.is_empty() {
        trigger = trigger
            .cursor_pointer()
            .hover(|style| style.bg(theme::panel_hi()))
            .on_click(cx.listener(|this, _, _, cx| this.toggle_pipeline_model_menu(cx)));
    }

    let mut block = div()
        .flex()
        .flex_col()
        .gap_1()
        .w(px(285.))
        .child(widgets::faint("Модель детектора табака"))
        .child(trigger);

    if open {
        let mut menu = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_1()
            .rounded(px(8.))
            .bg(theme::panel_soft())
            .border_1()
            .border_color(theme::border());
        if models.is_empty() {
            menu = menu.child(widgets::faint(
                "Обучите модель на вкладке «Обучение» — она появится здесь.",
            ));
        }
        for model in models {
            let active = current == Some(model.id.as_str());
            let id = model.id.clone();
            let metric = model
                .metric
                .as_ref()
                .map(|metric| metric.label())
                .unwrap_or_else(|| model.weights_label().to_string());
            let option = div()
                .id(SharedString::from(format!("pipeline-model-{id}")))
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .px_2()
                .h(px(30.))
                .rounded(px(6.))
                .cursor_pointer()
                .bg(if active {
                    theme::accent_soft()
                } else {
                    theme::panel()
                })
                .hover(|style| style.bg(theme::panel_hi()))
                .on_click(cx.listener(move |this, _, _, cx| {
                    this.select_pipeline_model(&id, cx)
                }))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(widgets::checkbox(active))
                        .child(
                            div()
                                .text_xs()
                                .text_color(if active {
                                    theme::text()
                                } else {
                                    theme::muted()
                                })
                                .child(model.id.clone()),
                        ),
                )
                .child(widgets::faint(metric).truncate());
            menu = menu.child(option);
        }
        block = block.child(menu);
    }
    block
}

fn model_summary(app: &VisualApp) -> Div {
    let mut row = div().flex().items_center().gap_2().flex_wrap();
    let Some(id) = app.pipeline.detector_model.as_deref() else {
        return row.child(widgets::faint(
            "Выберите модель: это включит детекцию табака для текущего кадра.",
        ));
    };
    let Some(model) = app.models.iter().find(|model| model.id == id) else {
        return row.child(widgets::faint("Модель ещё не найдена в реестре."));
    };
    row = row.child(widgets::chip(
        model.weights_label(),
        theme::ok(),
        theme::panel_soft(),
    ));
    if let Some(metric) = &model.metric {
        row = row.child(widgets::chip(metric.label(), theme::accent(), theme::accent_soft()));
    }
    let device = app.settings.predict_device_for(Some(id));
    if !device.is_empty() {
        row = row.child(widgets::faint(format!("устройство {device}")));
    }
    if app.pipeline.detection_loading {
        row = row
            .child(widgets::dot(theme::warn()))
            .child(widgets::faint(format!(
                "{} · {}",
                app.pipeline.detection_stage, app.pipeline.detection_detail
            )));
    }
    row
}

fn stages_row(app: &VisualApp, samples: &PipelineSamples, cx: &mut Context<VisualApp>) -> Div {
    let count = samples.count();
    let index = app.pipeline.index.min(count.saturating_sub(1));
    let name = samples
        .images
        .get(index)
        .map(|item| item.name())
        .unwrap_or_else(|| "кадр".into());
    let stages = app.pipeline.stages.as_ref();
    let size = stages.map(|set| format!("{}×{}", set.width, set.height));
    let detections_ready = app.pipeline.detections.is_some();
    let detection_placeholder = if app.pipeline.detection_error.is_some() {
        "Детектор не дал рамок"
    } else {
        "Считаю детектор…"
    };

    div()
        .flex()
        .gap_2()
        .w_full()
        .child(stage_card(
            1,
            "Кадр",
            "исходное изображение",
            stages.map(|set| set.frame.image.clone()),
            "Загружаю кадр…",
            theme::muted(),
            frame_controls(samples, index, &name, size, cx),
        ))
        .child(stage_card(
            2,
            "Детектор табака",
            "рамки выбранной модели",
            if detections_ready {
                stages.map(|set| set.detection.image.clone())
            } else {
                None
            },
            detection_placeholder,
            theme::warn(),
            detector_controls(app, cx),
        ))
        .child(stage_card(
            3,
            "Защитная область",
            "рамки с отступом",
            if detections_ready {
                stages.map(|set| set.protection.image.clone())
            } else {
                None
            },
            "Жду детекции…",
            theme::bad(),
            protection_controls(app, cx),
        ))
        .child(stage_card(
            4,
            "HSV-растительность",
            "цветовой порог",
            stages.map(|set| set.vegetation.image.clone()),
            "Считаю HSV…",
            theme::ok(),
            hsv_controls(app, cx),
        ))
        .child(stage_card(
            5,
            "Маска сорняков",
            "HSV минус защита",
            if detections_ready {
                stages.map(|set| set.weeds.image.clone())
            } else {
                None
            },
            "Жду детекции…",
            theme::blue(),
            weeds_controls(app, cx),
        ))
}

fn stage_card(
    number: usize,
    title: &'static str,
    subtitle: &'static str,
    image: Option<Arc<gpui::RenderImage>>,
    placeholder: impl Into<SharedString>,
    color: impl Into<Rgba>,
    controls: Div,
) -> Div {
    let color: Rgba = color.into();
    let mut area = div()
        .flex()
        .items_center()
        .justify_center()
        .w_full()
        .h(px(150.))
        .rounded(px(6.))
        .bg(theme::bg())
        .overflow_hidden();
    area = match image {
        Some(image) => area.child(img(image).object_fit(ObjectFit::Contain).w_full().h_full()),
        None => area.child(widgets::faint(placeholder)),
    };
    div()
        .flex()
        .flex_col()
        .gap_2()
        .flex_1()
        .min_w(px(0.))
        .p_2()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .w(px(20.))
                        .h(px(20.))
                        .rounded(px(5.))
                        .bg(theme::panel_soft())
                        .text_xs()
                        .text_color(color)
                        .child(format!("{number}")),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .min_w(px(0.))
                        .child(
                            div()
                                .text_xs()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(theme::text())
                                .child(title),
                        )
                        .child(widgets::faint(subtitle).truncate()),
                ),
        )
        .child(area)
        .child(controls)
}

fn frame_controls(
    samples: &PipelineSamples,
    index: usize,
    name: &str,
    size: Option<String>,
    cx: &mut Context<VisualApp>,
) -> Div {
    let count = samples.count();
    let enabled = count > 1;
    let name = name.to_string();
    let dataset = samples.dataset.clone();
    let split = samples.split.clone();
    div()
        .flex()
        .flex_col()
        .gap_2()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_1()
                .child(
                    widgets::button("‹", ButtonKind::Ghost, enabled)
                        .id("pipeline-prev")
                        .when(enabled, |button| {
                            button.on_click(
                                cx.listener(|this, _, _, cx| this.step_pipeline_sample(-1, cx)),
                            )
                        }),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text())
                        .child(format!("{} / {}", index + 1, count)),
                )
                .child(
                    widgets::button("›", ButtonKind::Ghost, enabled)
                        .id("pipeline-next")
                        .when(enabled, |button| {
                            button.on_click(
                                cx.listener(|this, _, _, cx| this.step_pipeline_sample(1, cx)),
                            )
                        }),
                ),
        )
        .child(widgets::faint(name).truncate())
        .child(widgets::faint(format!("{dataset} · {split}")).truncate())
        .when_some(size, |block, size| {
            block.child(widgets::faint(format!("предпросмотр {size}")))
        })
}

fn detector_controls(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let params = app.pipeline.params.sanitized();
    let mut block = div().flex().flex_col().gap_2().child(param_slider(
        "pipeline-conf",
        "Порог τ",
        format!("{:.2}", params.conf),
        params.conf,
        theme::warn(),
        |this, fraction, cx| this.set_pipeline_confidence(fraction, cx),
        cx,
    ));

    if let Some(detections) = app.pipeline.detections.as_ref() {
        let mut details = vec![
            format!(
                "{} рамок из {}",
                detections.count_at(params.conf),
                detections.boxes.len()
            ),
            format!("{:.0} мс", detections.elapsed_s * 1000.0),
        ];
        if !detections.device.is_empty() {
            details.push(detections.device.clone());
        }
        if !detections.weights_kind.is_empty() {
            details.push(detections.weights_kind.clone());
        }
        if let Some(stages) = app.pipeline.stages.as_ref() {
            details.push(format!("в защите {}", stages.stats.boxes));
        }
        block = block.child(widgets::faint(details.join(" · ")).truncate());
    } else if app.pipeline.detection_loading {
        block = block.child(widgets::faint("загружаю веса и считаю кадр…"));
    } else if app.pipeline.detector_model.is_none() {
        block = block.child(widgets::faint("модель не выбрана"));
    } else {
        block = block.child(widgets::faint("детекции ещё не получены"));
    }

    if app.pipeline.detection_loading {
        block = block
            .child(widgets::progress_bar(
                app.pipeline.detection_fraction,
                true,
                theme::warn(),
                "pipeline-detector-progress",
            ))
            .child(widgets::faint(format!(
                "{} · {}",
                app.pipeline.detection_stage, app.pipeline.detection_detail
            )));
    } else if let Some(message) = app.pipeline.detection_error.clone() {
        block = block.child(
            div()
                .p_1()
                .rounded(px(5.))
                .bg(theme::bad_soft())
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::bad())
                        .child(message)
                        .truncate(),
                ),
        );
    }
    block
}

fn protection_controls(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let params = app.pipeline.params.sanitized();
    div()
        .flex()
        .flex_col()
        .gap_2()
        .child(param_slider(
            "pipeline-padding",
            "Отступ p",
            format!("{} px", params.padding),
            params.padding as f32 / 64.0,
            theme::bad(),
            |this, fraction, cx| this.set_pipeline_padding(fraction, cx),
            cx,
        ))
        .child(widgets::faint("объединение рамок, расширенное на p"))
}

fn hsv_controls(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let params = app.pipeline.params.sanitized();
    let mask_only = app.pipeline.hsv_mask_only;
    div()
        .flex()
        .flex_col()
        .gap_2()
        .child(param_slider(
            "slider-h-min",
            "H мин",
            params.h_min.to_string(),
            params.h_min as f32 / 179.0,
            theme::ok(),
            |this, fraction, cx| this.set_pipeline_hsv(HsvChannel::HMin, fraction, cx),
            cx,
        ))
        .child(param_slider(
            "slider-h-max",
            "H макс",
            params.h_max.to_string(),
            params.h_max as f32 / 179.0,
            theme::ok(),
            |this, fraction, cx| this.set_pipeline_hsv(HsvChannel::HMax, fraction, cx),
            cx,
        ))
        .child(param_slider(
            "slider-s-min",
            "S мин",
            params.s_min.to_string(),
            params.s_min as f32 / 255.0,
            theme::ok(),
            |this, fraction, cx| this.set_pipeline_hsv(HsvChannel::SMin, fraction, cx),
            cx,
        ))
        .child(param_slider(
            "slider-v-min",
            "V мин",
            params.v_min.to_string(),
            params.v_min as f32 / 255.0,
            theme::ok(),
            |this, fraction, cx| this.set_pipeline_hsv(HsvChannel::VMin, fraction, cx),
            cx,
        ))
        .child(
            div()
                .flex()
                .items_center()
                .gap_1()
                .flex_wrap()
                .child(widgets::faint("Вид"))
                .child(toggle_chip(
                    "Наложение",
                    !mask_only,
                    "pipeline-hsv-view",
                    cx.listener(|this, _, _, cx| this.set_pipeline_hsv_view(false, cx)),
                ))
                .child(toggle_chip(
                    "Маска",
                    mask_only,
                    "pipeline-hsv-mask",
                    cx.listener(|this, _, _, cx| this.set_pipeline_hsv_view(true, cx)),
                )),
        )
        .when_some(app.pipeline.stages.as_ref(), |block, stages| {
            block.child(widgets::faint(format!(
                "растительность: {:.1} % кадра",
                stages.stats.vegetation * 100.0
            )))
        })
}

fn weeds_controls(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let params = app.pipeline.params.sanitized();
    let mut block = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(param_slider(
            "pipeline-min-area",
            "A_min",
            format!("{} px", params.min_area),
            params.min_area as f32 / 1000.0,
            theme::blue(),
            |this, fraction, cx| this.set_pipeline_min_area(fraction, cx),
            cx,
        ))
        .child(toggle_chip(
            "Фильтр контуров",
            params.filter_contours,
            "pipeline-contours",
            cx.listener(|this, _, _, cx| this.toggle_pipeline_contours(cx)),
        ));
    if app.pipeline.detections.is_some() {
        if let Some(stages) = app.pipeline.stages.as_ref() {
            block = block.child(widgets::faint(format!(
                "{:.1} % кадра · {} контуров, удалено {}",
                stages.stats.weeds * 100.0,
                stages.stats.kept_components,
                stages.stats.removed_components
            )));
        }
    } else {
        block = block.child(widgets::faint("сначала нужны рамки детектора"));
    }
    block
}

/// Ползунок этапа: значение меняется при движении, пересчёт — на отпускании.
fn param_slider(
    id: &'static str,
    label: &'static str,
    value: String,
    fraction: f32,
    color: Rgba,
    apply: impl Fn(&mut VisualApp, f32, &mut Context<VisualApp>) + 'static,
    cx: &mut Context<VisualApp>,
) -> Div {
    let change_weak = cx.weak_entity();
    let on_change = move |fraction: f32, _window: &mut Window, cx: &mut gpui::App| {
        let _ = change_weak.update(cx, |this, cx| apply(this, fraction, cx));
    };
    let release_weak = cx.weak_entity();
    let on_release = move |_window: &mut Window, cx: &mut gpui::App| {
        let _ = release_weak.update(cx, |this, cx| this.commit_pipeline(cx));
    };
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_2()
                .child(widgets::faint(label))
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text())
                        .child(value),
                ),
        )
        .child(widgets::slider(
            SharedString::from(id),
            fraction.clamp(0.0, 1.0),
            color,
            on_change,
            on_release,
        ))
}

fn toggle_chip(
    label: &'static str,
    active: bool,
    id: &'static str,
    handler: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    div()
        .id(id)
        .flex()
        .items_center()
        .gap_1()
        .h(px(24.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .cursor_pointer()
        .bg(if active {
            theme::selected()
        } else {
            theme::panel_soft()
        })
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(handler)
        .child(widgets::checkbox(active))
        .child(
            div()
                .text_xs()
                .text_color(if active {
                    theme::text()
                } else {
                    theme::muted()
                })
                .child(label),
        )
}

fn centered_card(message: &'static str) -> Div {
    div()
        .flex()
        .items_center()
        .justify_center()
        .h(px(220.))
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::muted(message))
}

fn failed_card(message: String, cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::bad_soft())
        .border_1()
        .border_color(theme::bad())
        .child(
            div()
                .text_sm()
                .text_color(theme::bad())
                .child(message),
        )
        .child(
            widgets::button("Повторить", ButtonKind::Ghost, true)
                .id("retry-pipeline")
                .on_click(cx.listener(|this, _, _, cx| this.load_pipeline_samples(cx))),
        )
}

fn error_banner(message: String) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .p_2()
        .rounded(px(6.))
        .bg(theme::bad_soft())
        .child(
            div()
                .text_xs()
                .text_color(theme::bad())
                .child(format!("Не удалось собрать этапы: {message}")),
        )
}
