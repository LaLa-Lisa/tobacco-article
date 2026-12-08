//! Страница «Пайплайн»: детектор табака и четыре маски одного кадра.
//!
//! Сверху выбирается модель табака — детектор или instance-сегментатор, — ниже
//! пять этапов идут в один ряд: исходный кадр, рамки и маски модели, защитная
//! область, HSV-маска и итоговая маска сорняков. У каждого этапа свои настройки;
//! они пересчитывают только этот кадр и не перезапускают модель, кроме смены
//! самой модели.

use std::sync::Arc;

use gpui::{
    Context, Div, ObjectFit, ParentElement, Rgba, SharedString, Stateful, Styled, Window, div, img,
    prelude::*, px,
};

use crate::app::{HsvChannel, PipelineLoad, VisualApp};
use crate::pages::scroll_area;
use crate::pipeline::{self, PipelineSamples};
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
        None if models.is_empty() => "Нет обученных моделей табака".to_string(),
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
        .child(widgets::faint("Модель табака: детекция или сегментация"))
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
    row = row.child(widgets::chip(
        model.task_label(),
        theme::muted(),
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

struct StageView {
    title: &'static str,
    subtitle: &'static str,
    image: Option<Arc<gpui::RenderImage>>,
    placeholder: String,
    color: Rgba,
    controls: Div,
}

/// Содержимое одного этапа. Один и тот же набор используется и в ряду из пяти
/// карточек, и в развёрнутом режиме.
fn stage_view(
    app: &VisualApp,
    samples: &PipelineSamples,
    index: usize,
    name: &str,
    size: Option<String>,
    cx: &mut Context<VisualApp>,
) -> StageView {
    let stages = app.pipeline.stages.as_ref();
    let detections_ready = app.pipeline.detections.is_some();
    // Подпись этапов зависит от задачи модели: детектор даёт только рамки,
    // instance-сегментатор — ещё и полигоны масок.
    let segmented = app
        .pipeline
        .detector_model
        .as_deref()
        .and_then(|id| app.models.iter().find(|model| model.id == id))
        .is_some_and(|model| model.task == "segment");
    let detection_placeholder = if app.pipeline.detection_error.is_some() {
        "Детектор не дал рамок".to_string()
    } else {
        "Считаю детектор…".to_string()
    };
    let frame_index = app.pipeline.index.min(samples.count().saturating_sub(1));
    match index {
        0 => StageView {
            title: "Кадр",
            subtitle: "исходное изображение",
            image: stages.map(|set| set.frame.image.clone()),
            placeholder: "Загружаю кадр…".into(),
            color: theme::muted(),
            controls: frame_controls(samples, frame_index, name, size, cx),
        },
        1 => StageView {
            title: "Детектор табака",
            subtitle: if segmented {
                "рамки и маски модели"
            } else {
                "рамки выбранной модели"
            },
            image: if detections_ready {
                stages.map(|set| set.detection.image.clone())
            } else {
                None
            },
            placeholder: detection_placeholder,
            color: theme::warn(),
            controls: detector_controls(app, cx),
        },
        2 => StageView {
            title: "Защитная область",
            subtitle: if segmented {
                "маски с отступом"
            } else {
                "рамки с отступом"
            },
            image: if detections_ready {
                stages.map(|set| set.protection.image.clone())
            } else {
                None
            },
            placeholder: "Жду детекции…".into(),
            color: theme::bad(),
            controls: protection_controls(app, cx),
        },
        3 => StageView {
            title: "HSV-растительность",
            subtitle: "цветовой порог",
            image: stages.map(|set| set.vegetation.image.clone()),
            placeholder: "Считаю HSV…".into(),
            color: theme::ok(),
            controls: hsv_controls(app, cx),
        },
        _ => StageView {
            title: "Маска сорняков",
            subtitle: "HSV минус защита",
            image: if detections_ready {
                stages.map(|set| set.weeds.image.clone())
            } else {
                None
            },
            placeholder: "Жду детекции…".into(),
            color: theme::blue(),
            controls: weeds_controls(app, cx),
        },
    }
}

fn stages_row(app: &VisualApp, samples: &PipelineSamples, cx: &mut Context<VisualApp>) -> Div {
    if let Some(index) = app.pipeline.focus {
        return focused_stage(app, samples, index, cx);
    }

    let count = samples.count();
    let index = app.pipeline.index.min(count.saturating_sub(1));
    let name = samples
        .images
        .get(index)
        .map(|item| item.name())
        .unwrap_or_else(|| "кадр".into());
    let size = app
        .pipeline
        .stages
        .as_ref()
        .map(|set| format!("{}×{}", set.width, set.height));

    let mut row = div().flex().gap_2().w_full();
    for stage in 0..5 {
        let view = stage_view(app, samples, stage, &name, size.clone(), cx);
        row = row.child(stage_card(stage, view, cx));
    }
    row
}

/// Одна панель на почти всё окно: крупная картинка слева, настройки справа.
fn focused_stage(
    app: &VisualApp,
    samples: &PipelineSamples,
    index: usize,
    cx: &mut Context<VisualApp>,
) -> Div {
    let index = index.min(4);
    let count = samples.count();
    let frame_index = app.pipeline.index.min(count.saturating_sub(1));
    let name = samples
        .images
        .get(frame_index)
        .map(|item| item.name())
        .unwrap_or_else(|| "кадр".into());
    let size = app
        .pipeline
        .stages
        .as_ref()
        .map(|set| format!("{}×{}", set.width, set.height));
    let StageView {
        title,
        subtitle,
        image,
        placeholder,
        color,
        controls,
    } = stage_view(app, samples, index, &name, size, cx);

    div()
        .flex()
        .flex_col()
        .gap_3()
        .w_full()
        .child(
            div()
                .flex()
                .items_center()
                .justify_between()
                .gap_3()
                .flex_wrap()
                .child(stage_header(index + 1, title, subtitle, color))
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_1()
                        .child(icon_button(
                            "‹",
                            "pipeline-focus-prev".into(),
                            cx.listener(|this, _, _, cx| this.step_pipeline_focus(-1, cx)),
                        ))
                        .child(widgets::faint(format!("{} / 5", index + 1)))
                        .child(icon_button(
                            "›",
                            "pipeline-focus-next".into(),
                            cx.listener(|this, _, _, cx| this.step_pipeline_focus(1, cx)),
                        ))
                        .child(icon_button(
                            "✕",
                            "pipeline-focus-close".into(),
                            cx.listener(|this, _, _, cx| this.set_pipeline_focus(None, cx)),
                        )),
                ),
        )
        .child(
            div()
                .flex()
                .gap_3()
                .items_start()
                .w_full()
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .flex_1()
                        .min_w(px(0.))
                        .child(
                            image_area(image, placeholder, 480.0)
                                .border_1()
                                .border_color(theme::border()),
                        )
                        .child(widgets::faint(
                            "Стрелки переключают этап, ✕ возвращает ряд из пяти карточек.",
                        )),
                )
                .child(
                    div()
                        .flex()
                        .flex_col()
                        .gap_2()
                        .w(px(300.))
                        .p_3()
                        .rounded(px(10.))
                        .bg(theme::panel())
                        .border_1()
                        .border_color(theme::border())
                        .child(widgets::faint("Настройки этапа"))
                        .child(controls),
                ),
        )
}

fn stage_card(index: usize, view: StageView, cx: &mut Context<VisualApp>) -> Div {
    let StageView {
        title,
        subtitle,
        image,
        placeholder,
        color,
        controls,
    } = view;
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
                .justify_between()
                .gap_2()
                .child(stage_header(index + 1, title, subtitle, color))
                .child(icon_button(
                    "⤢",
                    format!("pipeline-focus-{index}"),
                    cx.listener(move |this, _, _, cx| this.toggle_pipeline_focus(index, cx)),
                )),
        )
        .child(image_area(image, placeholder, 150.0))
        .child(controls)
}

fn stage_header(number: usize, title: &'static str, subtitle: &'static str, color: Rgba) -> Div {
    div()
        .flex()
        .items_center()
        .gap_2()
        .flex_1()
        .min_w(px(0.))
        .child(
            div()
                .flex()
                .flex_none()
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
                        .child(title)
                        .truncate(),
                )
                .child(widgets::faint(subtitle).truncate()),
        )
}

fn image_area(
    image: Option<Arc<gpui::RenderImage>>,
    placeholder: String,
    height: f32,
) -> Div {
    let mut area = div()
        .flex()
        .items_center()
        .justify_center()
        .w_full()
        .h(px(height))
        .rounded(px(6.))
        .bg(theme::bg())
        .overflow_hidden();
    area = match image {
        Some(image) => area.child(img(image).object_fit(ObjectFit::Contain).w_full().h_full()),
        None => area.child(widgets::faint(placeholder)),
    };
    area
}

fn icon_button(
    icon: &'static str,
    id: String,
    handler: impl Fn(&gpui::ClickEvent, &mut Window, &mut gpui::App) + 'static,
) -> Stateful<Div> {
    div()
        .id(SharedString::from(id))
        .flex()
        .items_center()
        .justify_center()
        .flex_none()
        .w(px(22.))
        .h(px(22.))
        .rounded(px(5.))
        .border_1()
        .border_color(theme::border())
        .bg(theme::panel_soft())
        .text_sm()
        .text_color(theme::muted())
        .cursor_pointer()
        .hover(|style| style.bg(theme::panel_hi()).text_color(theme::text()))
        .on_click(handler)
        .child(icon)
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
    let mut block = div()
        .flex()
        .flex_col()
        .gap_2()
        .child(param_slider(
            "pipeline-conf",
            "Порог τ",
            format!("{:.2}", params.conf),
            params.conf,
            theme::warn(),
            |this, fraction, cx| this.set_pipeline_confidence(fraction, cx),
            cx,
        ))
        .child(toggle_chip(
            "С датасетом",
            app.pipeline.compare_detection,
            "pipeline-compare-detection",
            cx.listener(|this, _, _, cx| this.toggle_pipeline_compare_detection(cx)),
        ));

    if app.pipeline.compare_detection {
        block = block.child(comparison_legend(&[
            (rgba(pipeline::BOX_RGBA), "модель"),
            (rgba(pipeline::GT_BOX_RGBA), "датасет"),
        ]));
        if let Some(stages) = app.pipeline.stages.as_ref() {
            if stages.stats.gt_boxes == 0 {
                block = block.child(widgets::faint("в датасете нет рамок табака"));
            } else {
                block = block.child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .flex_wrap()
                        .child(widgets::faint(format!(
                            "совпало {}",
                            stages.stats.matched_boxes
                        )).text_color(theme::ok()))
                        .child(widgets::faint(format!(
                            "лишних {}",
                            stages.stats.extra_boxes
                        )).text_color(theme::bad()))
                        .child(widgets::faint(format!(
                            "пропущено {}",
                            stages.stats.missed_boxes
                        )).text_color(theme::blue())),
                );
            }
        }
    }

    if let Some(detections) = app.pipeline.detections.as_ref() {
        let masks = detections.masks_at(params.conf);
        let mut details = vec![format!(
            "{} рамок из {}",
            detections.count_at(params.conf),
            detections.boxes.len()
        )];
        if masks > 0 {
            details.push(format!("{masks} масок"));
        }
        details.push(format!("{:.0} мс", detections.elapsed_s * 1000.0));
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
        .child(widgets::faint("объединение масок и рамок, расширенное на p"))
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
        ))
        .child(toggle_chip(
            "С датасетом",
            app.pipeline.compare_weeds,
            "pipeline-compare-weeds",
            cx.listener(|this, _, _, cx| this.toggle_pipeline_compare_weeds(cx)),
        ));
    if app.pipeline.compare_weeds {
        match app.pipeline.stages.as_ref() {
            Some(stages) if stages.truth_mask => {
                block = block.child(comparison_legend(&[
                    (theme::ok(), "верно"),
                    (theme::bad(), "лишнее"),
                    (theme::blue(), "пропущено"),
                ]));
                if let (Some(iou), Some(precision), Some(recall)) = (
                    stages.stats.weed_iou,
                    stages.stats.weed_precision,
                    stages.stats.weed_recall,
                ) {
                    block = block.child(
                        widgets::faint(format!(
                            "IoU {iou:.2} · P {precision:.2} · R {recall:.2}"
                        ))
                        .truncate(),
                    );
                }
            }
            Some(_) => {
                block = block.child(widgets::faint("у кадра нет эталонной маски"));
            }
            None => {
                block = block.child(widgets::faint("считаю эталон…"));
            }
        }
    }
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

/// Ползунок этапа: и значение, и картинки обновляются прямо при движении.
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

fn rgba(color: [u8; 3]) -> Rgba {
    gpui::rgb(((color[0] as u32) << 16) | ((color[1] as u32) << 8) | color[2] as u32)
}

fn comparison_legend(items: &[(Rgba, &'static str)]) -> Div {
    let mut row = div().flex().items_center().gap_2().flex_wrap();
    for (color, label) in items {
        // Точка и подпись переносятся вместе, а не отдельными элементами.
        row = row.child(
            div()
                .flex()
                .flex_none()
                .items_center()
                .gap_1()
                .child(widgets::dot(*color))
                .child(widgets::faint(*label)),
        );
    }
    row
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
