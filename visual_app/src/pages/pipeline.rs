//! Страница «Пайплайн»: этапы конвейера маски сорняков и разбор реального кадра.
//!
//! Схема и параметры этапов читаются из описания конвейера, а панели внизу
//! считаются локально: рамки табака из разметки, защитная область, HSV-порог и
//! итоговая маска сорняков. Сравнение с `semantic_masks` показывает метрики
//! `weed_masks.py` на выбранном кадре.

use gpui::{
    Context, Div, ObjectFit, ParentElement, SharedString, Stateful, Styled, div, img, prelude::*,
    px,
};

use crate::app::{HsvChannel, PipelineLoad, VisualApp};
use crate::pages::scroll_area;
use crate::pipeline::{self, Preset};
use crate::theme;
use crate::widgets::{self, ButtonKind};

pub fn pipeline_page(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    div()
        .flex()
        .flex_col()
        .flex_1()
        .min_h_0()
        .gap_3()
        .child(flow_card())
        .child(parameters_card(app))
        .child(contents(app, cx))
}

fn contents(app: &VisualApp, cx: &mut Context<VisualApp>) -> impl gpui::IntoElement {
    let mut list = scroll_area("pipeline-scroll");
    list = list.child(section_header(
        "Этапы",
        "Что происходит с кадром и какая ошибка ограничивает каждый шаг.",
    ));
    list = list.child(stages_grid());
    list = list.child(section_header(
        "Варианты абляции",
        "Четыре варианта из mask_config.json: от диагностического контроля до итоговой маски.",
    ));
    list = list.child(variants_grid());
    list = list.child(section_header(
        "Разбор кадра",
        "Панели считаются по выбранному кадру: рамки, защита, HSV и маска сорняков.",
    ));
    list.child(live_card(app, cx))
}

fn flow_card() -> Div {
    let mut row = div().flex().items_center().gap_2().flex_wrap();
    for (index, stage) in pipeline::STAGES.iter().enumerate() {
        if index > 0 {
            row = row.child(
                div()
                    .text_sm()
                    .text_color(theme::accent())
                    .child("→"),
            );
        }
        row = row.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .h(px(34.))
                .px_3()
                .rounded(px(8.))
                .bg(theme::panel())
                .border_1()
                .border_color(theme::border())
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_center()
                        .w(px(20.))
                        .h(px(20.))
                        .rounded(px(5.))
                        .bg(theme::accent_soft())
                        .text_xs()
                        .text_color(theme::accent())
                        .child(format!("{}", index + 1)),
                )
                .child(
                    div()
                        .text_xs()
                        .text_color(theme::text())
                        .child(stage.title),
                ),
        );
    }
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border())
        .child(row)
        .child(widgets::faint(
            "Пайплайн заканчивается маской сорняков: координаты воздействия и робот в него не входят.",
        ))
}

fn parameters_card(app: &VisualApp) -> Div {
    let params = app.pipeline.params.sanitized();
    let mut row = div().flex().items_start().gap_4().flex_wrap();
    row = row.child(parameter_block(
        "Детектор табака",
        &[
            "confidence τ = 0.25".to_string(),
            "imgsz = 1024 px".to_string(),
            "класс: tobacco (0)".to_string(),
        ],
    ));
    row = row.child(parameter_block(
        "Защитная область",
        &[
            format!("отступ p = {} px", params.padding),
            "объединение рамок".to_string(),
            "класс-независимая маска".to_string(),
        ],
    ));
    row = row.child(parameter_block(
        "HSV-растительность",
        &[
            format!("H ∈ [{}, {}]", params.h_min, params.h_max),
            format!("S ≥ {}", params.s_min),
            format!("V ≥ {}", params.v_min),
        ],
    ));
    row = row.child(parameter_block(
        "Маска сорняков",
        &[
            format!("A_min = {} px", params.min_area),
            if params.filter_contours {
                "фильтр контуров включён".to_string()
            } else {
                "фильтр контуров выключен".to_string()
            },
            "источник: mask_config.json".to_string(),
        ],
    ));
    div()
        .flex()
        .flex_col()
        .gap_2()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border())
        .child(widgets::faint(
            "Параметры совпадают с experiments/results/masks/mask_config.json; текущий кадр \
             пересчитывается при изменении порогов.",
        ))
        .child(row)
}

fn parameter_block(title: &'static str, values: &[String]) -> Div {
    let mut block = div()
        .flex()
        .flex_col()
        .gap_1()
        .flex_1()
        .min_w(px(210.))
        .child(
            div()
                .text_xs()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(theme::text())
                .child(title),
        );
    for value in values {
        block = block.child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(widgets::dot(theme::accent()))
                .child(widgets::faint(value.clone())),
        );
    }
    block
}

fn stages_grid() -> Div {
    let mut grid = div().grid().grid_cols(2).gap_3();
    for stage in pipeline::STAGES.iter() {
        grid = grid.child(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .p_3()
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
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(theme::text())
                                .child(stage.title),
                        )
                        .child(widgets::faint(stage.short)),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(theme::muted())
                        .child(stage.detail),
                )
                .child(
                    div()
                        .flex()
                        .items_center()
                        .p_2()
                        .rounded(px(6.))
                        .bg(theme::panel_soft())
                        .child(
                            div()
                                .text_xs()
                                .font_family(if cfg!(windows) { "Consolas" } else { "Menlo" })
                                .text_color(theme::accent())
                                .child(stage.formula),
                        ),
                ),
        );
    }
    grid
}

fn variants_grid() -> Div {
    let mut grid = div().grid().grid_cols(2).gap_3();
    for variant in pipeline::VARIANTS.iter() {
        let final_variant = variant.id == "final_contour_filtering";
        grid = grid.child(
            div()
                .flex()
                .flex_col()
                .gap_2()
                .p_3()
                .rounded(px(10.))
                .bg(if final_variant {
                    theme::accent_soft()
                } else {
                    theme::panel()
                })
                .border_1()
                .border_color(if final_variant {
                    theme::accent()
                } else {
                    theme::border()
                })
                .child(
                    div()
                        .flex()
                        .items_center()
                        .justify_between()
                        .gap_2()
                        .child(
                            div()
                                .text_sm()
                                .font_weight(gpui::FontWeight::SEMIBOLD)
                                .text_color(theme::text())
                                .child(variant.title),
                        )
                        .child(widgets::faint(variant.id)),
                )
                .child(
                    div()
                        .text_sm()
                        .text_color(theme::muted())
                        .child(variant.detail),
                )
                .when(final_variant, |card| {
                    card.child(widgets::chip(
                        "итоговая маска",
                        theme::accent(),
                        theme::panel(),
                    ))
                }),
        );
    }
    grid
}

fn live_card(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let card = div()
        .flex()
        .flex_col()
        .gap_3()
        .p_3()
        .rounded(px(10.))
        .bg(theme::panel())
        .border_1()
        .border_color(theme::border());

    match &app.pipeline.load {
        PipelineLoad::Empty | PipelineLoad::Loading => card.child(
            div()
                .flex()
                .items_center()
                .justify_center()
                .h(px(160.))
                .child(widgets::muted("Загружаю выборку датасета…")),
        ),
        PipelineLoad::Failed(message) => card
            .child(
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
                            .child(message.clone()),
                    ),
            )
            .child(
                widgets::button("Повторить", ButtonKind::Ghost, true)
                    .id("retry-pipeline")
                    .on_click(cx.listener(|this, _, _, cx| this.load_pipeline_samples(cx))),
            ),
        PipelineLoad::Ready(samples) => {
            let index = app.pipeline.index.min(samples.count().saturating_sub(1));
            let name = samples
                .images
                .get(index)
                .map(|item| item.name())
                .unwrap_or_else(|| "кадр".into());
            let mut body = div().flex().flex_col().gap_3();
            body = body.child(sample_toolbar(app, samples, index, &name, cx));
            body = body.child(panels(app));
            body = body.child(stats_row(app));
            body = body.child(controls(app, cx));
            body = body.child(widgets::faint(
                "Рамки табака берутся из YOLO-разметки (класс 0), а не из детектора: панели \
                 показывают вклад HSV и защиты, но не качество модели. Метрики считаются на \
                 предпросмотре и сравниваются с semantic_masks (1 — табак, 2 — сорняк).",
            ));
            card.child(body)
        }
    }
}

fn sample_toolbar(
    app: &VisualApp,
    samples: &pipeline::PipelineSamples,
    index: usize,
    name: &str,
    cx: &mut Context<VisualApp>,
) -> Div {
    let count = samples.count();
    div()
        .flex()
        .items_center()
        .justify_between()
        .gap_3()
        .flex_wrap()
        .child(
            div()
                .flex()
                .flex_col()
                .gap_1()
                .flex_1()
                .min_w_0()
                .child(
                    div()
                        .flex()
                        .items_center()
                        .gap_2()
                        .child(widgets::dot(theme::ok()))
                        .child(
                            div()
                                .text_sm()
                                .text_color(theme::text())
                                .child(name.to_string()),
                        )
                        .child(widgets::chip(
                            format!("выборка {}", samples.split),
                            theme::blue(),
                            theme::blue_soft(),
                        )),
                )
                .child(widgets::faint(format!(
                    "{} · кадр {} из {}",
                    samples.dataset,
                    index + 1,
                    count
                ))),
        )
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    widgets::button("‹", ButtonKind::Ghost, count > 1)
                        .id("pipeline-prev")
                        .when(count > 1, |button| {
                            button.on_click(
                                cx.listener(|this, _, _, cx| this.step_pipeline_sample(-1, cx)),
                            )
                        }),
                )
                .child(
                    widgets::button("›", ButtonKind::Ghost, count > 1)
                        .id("pipeline-next")
                        .when(count > 1, |button| {
                            button.on_click(
                                cx.listener(|this, _, _, cx| this.step_pipeline_sample(1, cx)),
                            )
                        }),
                )
                .when(app.pipeline.stage_loading, |row| {
                    row.child(widgets::faint("считаю этапы…"))
                })
                .child(
                    widgets::button("Обновить датасет", ButtonKind::Ghost, true)
                        .id("pipeline-reload")
                        .on_click(cx.listener(|this, _, _, cx| this.load_pipeline_samples(cx))),
                ),
        )
}

fn panels(app: &VisualApp) -> Div {
    let error = app.pipeline.stage_error.clone();
    let stages = app.pipeline.stages.as_ref();
    let mut grid = div().grid().grid_cols(2).gap_3();

    if let Some(message) = error {
        return div()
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
            );
    }

    let panels: [(
        &'static str,
        &'static str,
        [u8; 3],
        Option<std::sync::Arc<gpui::RenderImage>>,
    ); 4] = [
        (
            "Кадр и рамки табака",
            "жёлтые рамки — разметка",
            [255, 214, 48],
            stages.map(|set| set.frame.image.clone()),
        ),
        (
            "Защитная область",
            "красное — запрещено считать сорняком",
            [248, 113, 113],
            stages.map(|set| set.protection.image.clone()),
        ),
        (
            "HSV-растительность",
            "зелёное — проходит цветовой порог",
            [74, 222, 128],
            stages.map(|set| set.vegetation.image.clone()),
        ),
        (
            "Маска сорняков",
            "синее — итоговая маска",
            [56, 189, 248],
            stages.map(|set| set.weeds.image.clone()),
        ),
    ];

    for (title, legend, color, image) in panels {
        let mut panel = div()
            .flex()
            .flex_col()
            .gap_1()
            .p_2()
            .rounded(px(8.))
            .bg(theme::panel_soft())
            .border_1()
            .border_color(theme::border())
            .child(
                div()
                    .flex()
                    .items_center()
                    .justify_between()
                    .gap_2()
                    .child(
                        div()
                            .text_xs()
                            .text_color(theme::text())
                            .child(title),
                    )
                    .child(
                        div()
                            .flex()
                            .items_center()
                            .gap_1()
                            .child(widgets::dot(gpui::rgb(
                                ((color[0] as u32) << 16) | ((color[1] as u32) << 8) | color[2] as u32,
                            )))
                            .child(widgets::faint(legend)),
                    ),
            );
        let area = div()
            .flex()
            .items_center()
            .justify_center()
            .h(px(230.))
            .rounded(px(6.))
            .bg(theme::bg())
            .overflow_hidden();
        panel = match image {
            Some(image) => panel.child(
                area.child(
                    img(image)
                        .object_fit(ObjectFit::Contain)
                        .w_full()
                        .h_full(),
                ),
            ),
            None => panel.child(area.child(widgets::faint("Считаю этапы…"))),
        };
        grid = grid.child(panel);
    }
    grid
}

fn stats_row(app: &VisualApp) -> Div {
    let Some(stages) = app.pipeline.stages.as_ref() else {
        return div().child(widgets::faint("Метрики появятся после первого расчёта."));
    };
    let stats = &stages.stats;
    let mut row = div().flex().items_center().gap_2().flex_wrap();
    row = row.child(stat_chip("боксов", format!("{}", stats.boxes), theme::text()));
    row = row.child(stat_chip(
        "предпросмотр",
        format!("{}×{}", stages.width, stages.height),
        theme::faint(),
    ));
    row = row.child(stat_chip(
        "растительность",
        percent(stats.vegetation),
        theme::ok(),
    ));
    row = row.child(stat_chip("сорняки", percent(stats.weeds), theme::blue()));
    if let Some(value) = stats.gt_weed {
        row = row.child(stat_chip("эталон: сорняки", percent(value), theme::muted()));
    }
    if let Some(value) = stats.gt_crop {
        row = row.child(stat_chip("эталон: табак", percent(value), theme::muted()));
    }
    if let Some(value) = stats.weed_iou {
        row = row.child(stat_chip("Weed IoU", decimal(value), theme::accent()));
    }
    if let Some(value) = stats.weed_precision {
        row = row.child(stat_chip("precision", decimal(value), theme::blue()));
    }
    if let Some(value) = stats.weed_recall {
        row = row.child(stat_chip("recall", decimal(value), theme::ok()));
    }
    if let Some(value) = stats.crop_to_weed {
        row = row.child(stat_chip("crop→weed", percent(value), theme::bad()));
    }
    if let Some(value) = stats.weed_in_protection {
        row = row.child(stat_chip("потеряно в защите", percent(value), theme::warn()));
    }
    if let Some(value) = stats.crop_outside_protection {
        row = row.child(stat_chip("табак вне защиты", percent(value), theme::warn()));
    }
    if stages.params.filter_contours {
        row = row.child(stat_chip(
            "контуры",
            format!("{} / −{}", stats.kept_components, stats.removed_components),
            theme::faint(),
        ));
    }
    row
}

fn stat_chip(label: &'static str, value: String, color: gpui::Rgba) -> Div {
    div()
        .flex()
        .items_center()
        .gap_2()
        .h(px(24.))
        .px_2()
        .rounded(px(6.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border())
        .child(widgets::dot(color))
        .child(widgets::faint(label))
        .child(
            div()
                .text_xs()
                .text_color(theme::text())
                .child(value),
        )
}

fn percent(value: f32) -> String {
    format!("{:.1} %", (value * 100.0).clamp(0.0, 100.0))
}

fn decimal(value: f32) -> String {
    format!("{value:.3}")
}

fn controls(app: &VisualApp, cx: &mut Context<VisualApp>) -> Div {
    let params = app.pipeline.params.sanitized();
    let mut block = div()
        .flex()
        .flex_col()
        .gap_3()
        .p_3()
        .rounded(px(8.))
        .bg(theme::panel_soft())
        .border_1()
        .border_color(theme::border());

    let mut presets = div()
        .flex()
        .items_center()
        .gap_2()
        .flex_wrap()
        .child(widgets::faint("Пресеты HSV"));
    for preset in [Preset::Narrow, Preset::Default, Preset::Wide] {
        let active = params.h_min == preset.params().h_min
            && params.h_max == preset.params().h_max
            && params.s_min == preset.params().s_min
            && params.v_min == preset.params().v_min;
        presets = presets.child(preset_chip(active, preset, cx));
    }
    presets = presets
        .child(widgets::faint("·"))
        .child(widgets::faint("Отпустите ползунок, чтобы пересчитать кадр"));
    block = block.child(presets);

    block = block.child(
        div()
            .grid()
            .grid_cols(2)
            .gap_3()
            .child(hsv_slider(
                app,
                "slider-h-min",
                "H нижняя",
                params.h_min,
                179,
                HsvChannel::HMin,
                cx,
            ))
            .child(hsv_slider(
                app,
                "slider-h-max",
                "H верхняя",
                params.h_max,
                179,
                HsvChannel::HMax,
                cx,
            ))
            .child(hsv_slider(
                app,
                "slider-s-min",
                "S минимум",
                params.s_min,
                255,
                HsvChannel::SMin,
                cx,
            ))
            .child(hsv_slider(
                app,
                "slider-v-min",
                "V минимум",
                params.v_min,
                255,
                HsvChannel::VMin,
                cx,
            )),
    );

    let minus_padding = cx.listener(|this, _, _, cx| this.bump_pipeline_padding(-1, cx));
    let plus_padding = cx.listener(|this, _, _, cx| this.bump_pipeline_padding(1, cx));
    let minus_area = cx.listener(|this, _, _, cx| this.bump_pipeline_min_area(-10, cx));
    let plus_area = cx.listener(|this, _, _, cx| this.bump_pipeline_min_area(10, cx));

    block = block.child(
        div()
            .flex()
            .items_center()
            .gap_4()
            .flex_wrap()
            .child(stepper_block(
                "Отступ защиты, px",
                params.padding.to_string(),
                params.padding > 0,
                params.padding < 64,
                minus_padding,
                plus_padding,
            ))
            .child(stepper_block(
                "A_min, px",
                params.min_area.to_string(),
                params.min_area > 0,
                params.min_area < 2000,
                minus_area,
                plus_area,
            ))
            .child(
                widgets::button(
                    if params.filter_contours {
                        "Фильтр контуров: вкл"
                    } else {
                        "Фильтр контуров: выкл"
                    },
                    ButtonKind::Ghost,
                    true,
                )
                .id("pipeline-contours")
                .on_click(cx.listener(|this, _, _, cx| this.toggle_pipeline_contours(cx))),
            ),
    );
    block
}

fn hsv_slider(
    app: &VisualApp,
    id: &'static str,
    label: &'static str,
    value: u8,
    max: u16,
    channel: HsvChannel,
    cx: &mut Context<VisualApp>,
) -> Div {
    let fraction = value as f32 / max as f32;
    let change = cx.listener(move |this, fraction: &f32, _, cx| {
        this.set_pipeline_hsv(channel, *fraction, cx);
    });
    let on_change = move |fraction: f32, window: &mut gpui::Window, cx: &mut gpui::App| {
        change(&fraction, window, cx);
    };
    let weak = cx.weak_entity();
    let on_release = move |_window: &mut gpui::Window, cx: &mut gpui::App| {
        let _ = weak.update(cx, |this, cx| this.commit_pipeline(cx));
    };
    let _ = app;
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
                .child(widgets::muted(value.to_string())),
        )
        .child(widgets::slider(
            SharedString::from(id),
            fraction,
            theme::accent(),
            on_change,
            on_release,
        ))
}

fn preset_chip(active: bool, preset: Preset, cx: &mut Context<VisualApp>) -> Stateful<Div> {
    let id = format!("pipeline-preset-{}", preset.label());
    div()
        .id(SharedString::from(id))
        .flex()
        .items_center()
        .gap_2()
        .h(px(26.))
        .px_2()
        .rounded(px(6.))
        .border_1()
        .cursor_pointer()
        .text_xs()
        .bg(if active {
            theme::accent_soft()
        } else {
            theme::panel()
        })
        .border_color(if active {
            theme::accent()
        } else {
            theme::border()
        })
        .text_color(if active {
            theme::accent()
        } else {
            theme::muted()
        })
        .hover(|style| style.bg(theme::panel_hi()))
        .on_click(cx.listener(move |this, _, _, cx| this.apply_pipeline_preset(preset, cx)))
        .child(widgets::checkbox(active))
        .child(preset.label())
}

fn stepper_block(
    title: &'static str,
    value: String,
    minus_enabled: bool,
    plus_enabled: bool,
    minus: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
    plus: impl Fn(&gpui::ClickEvent, &mut gpui::Window, &mut gpui::App) + 'static,
) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .child(widgets::faint(title))
        .child(
            div()
                .flex()
                .items_center()
                .gap_2()
                .child(
                    widgets::stepper_button("−", minus_enabled)
                        .id(SharedString::from(format!("minus-{title}")))
                        .when(minus_enabled, |button| button.on_click(minus)),
                )
                .child(
                    div()
                        .min_w(px(34.))
                        .text_sm()
                        .text_color(theme::text())
                        .text_center()
                        .child(value),
                )
                .child(
                    widgets::stepper_button("+", plus_enabled)
                        .id(SharedString::from(format!("plus-{title}")))
                        .when(plus_enabled, |button| button.on_click(plus)),
                ),
        )
}

fn section_header(title: &'static str, subtitle: &'static str) -> Div {
    div()
        .flex()
        .flex_col()
        .gap_1()
        .pt_2()
        .child(
            div()
                .text_sm()
                .font_weight(gpui::FontWeight::SEMIBOLD)
                .text_color(theme::text())
                .child(title),
        )
        .child(widgets::faint(subtitle))
}
