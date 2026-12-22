//! Native Loom Studio interface. All controls dispatch the same application messages.
use super::*;
use iced::{
    widget::{button, column, container, row, scrollable, svg, text, text_input, Space},
    Alignment::Center,
    Border, Color, Font,
    Length::Fill,
    Shadow, Vector,
};

const PAPER: u32 = 0xfdfcf9;
const BAR: u32 = 0xf5f5f3;
const INK: u32 = 0x232321;
const MUTED: u32 = 0x6a6964;
const LINE: u32 = 0xe4e3de;
const ORANGE: u32 = 0xf2602c;
const RED: u32 = 0xb22f28;
const THREAD: u16 = 752;

fn rgb(hex: u32) -> Color {
    Color::from_rgb8((hex >> 16) as u8, (hex >> 8) as u8, hex as u8)
}

fn bold() -> Font {
    Font {
        weight: iced::font::Weight::Bold,
        ..Font::default()
    }
}

// Inline vector artwork keeps the symbols crisp at fractional desktop scaling
// and avoids relying on the user's system font for pictograms.
const PANEL: &str = "M5 4H19Q21 4 21 6V18Q21 20 19 20H5Q3 20 3 18V6Q3 4 5 4Z M9 4V20";
const SEARCH: &str = "M17 10.5A6.5 6.5 0 1 1 4 10.5A6.5 6.5 0 1 1 17 10.5M15 15L21 21";
const SLIDERS: &str = "M3 7H7M13 7H21M3 17H12M18 17H21M13 7A3 3 0 1 1 7 7A3 3 0 1 1 13 7M18 17A3 3 0 1 1 12 17A3 3 0 1 1 18 17";
const PEN: &str = "M4 20L5 15L16 4Q17.5 2.5 19 4L20 5Q21.5 6.5 20 8L9 19Z M14 6L18 10";
const TRASH: &str = "M3 6H21M9 6V3H15V6M6 6L7 21H17L18 6M10 10V17M14 10V17";
const COPY: &str = "M9 9H21V21H9Z M15 6V3H3V15H6";
const AGAIN: &str = "M4 4V10H10M4 10A8.3 8.3 0 1 1 5 16";
const MESSAGE: &str = "M6 4H18Q21 4 21 7V14Q21 17 18 17H10L4 21V17Q3 16 3 14V7Q3 4 6 4Z";
const CODE: &str = "M7 6L1.5 12L7 18M17 6L22.5 12L17 18M14 4L10 20";
const CHART: &str = "M4 4V20H21M9 15V11M14 15V6M19 15V9";
const BOOK: &str = "M12 6Q8 3 2 5V19Q8 17 12 20Q16 17 22 19V5Q16 3 12 6V20";
fn ribbon(size: u16, large: bool) -> Element<'static, Msg> {
    use iced::widget::image::{Handle, Image};
    use std::sync::OnceLock;
    static HERO: OnceLock<Handle> = OnceLock::new();
    static MARK: OnceLock<Handle> = OnceLock::new();
    let handle = if large {
        HERO.get_or_init(|| Handle::from_bytes(include_bytes!("../assets/ribbon.png").as_slice()))
    } else {
        MARK.get_or_init(|| Handle::from_bytes(include_bytes!("../assets/icon.png").as_slice()))
    };
    Image::new(handle.clone())
        .width(if large {
            (size as f32 * 640.0 / 510.0) as u16
        } else {
            size
        })
        .height(size)
        .into()
}

fn symbol(path: &str, size: u16, color: u32) -> Element<'static, Msg> {
    let line = 1.8;
    let data = format!(
        r##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24" viewBox="0 0 24 24"><path d="{path}" fill="none" stroke="#{color:06x}" stroke-width="{line}" stroke-linejoin="round" stroke-linecap="round"/></svg>"##
    );
    svg(svg::Handle::from_memory(data.into_bytes()))
        .width(size)
        .height(size)
        .into()
}

fn icon(path: &str) -> Element<'static, Msg> {
    symbol(path, 17, 0x55544f)
}

fn card(bg: u32, radius: f32, outlined: bool) -> container::Style {
    container::Style {
        background: Some(rgb(bg).into()),
        border: Border {
            radius: radius.into(),
            width: if outlined { 1.0 } else { 0.0 },
            color: rgb(LINE),
        },
        ..Default::default()
    }
}

fn elevated(_: &Theme) -> container::Style {
    container::Style {
        shadow: Shadow {
            color: Color::from_rgba(0.13, 0.10, 0.05, 0.075),
            offset: Vector::new(0.0, 5.0),
            blur_radius: 18.0,
        },
        ..card(0xffffff, 23.0, true)
    }
}

fn bare_input(_: &Theme, _: text_input::Status) -> text_input::Style {
    text_input::Style {
        background: Color::TRANSPARENT.into(),
        border: Border::default(),
        icon: rgb(MUTED),
        placeholder: rgb(0x807e78),
        value: rgb(INK),
        selection: rgb(0xffdbc9),
    }
}

fn field(theme: &Theme, status: text_input::Status) -> text_input::Style {
    let edge = if matches!(status, text_input::Status::Focused) {
        ORANGE
    } else {
        LINE
    };
    text_input::Style {
        background: Color::WHITE.into(),
        border: Border {
            radius: 11.0.into(),
            width: 1.0,
            color: rgb(edge),
        },
        ..bare_input(theme, status)
    }
}

#[derive(Clone, Copy)]
enum Kind {
    Quiet,
    Selected,
    Chip,
    Dark,
    Send,
    Danger,
}

fn action<'a>(label: impl Into<Element<'a, Msg>>, kind: Kind) -> button::Button<'a, Msg> {
    button(label).padding([9, 12]).style(move |_, status| {
        let over = matches!(status, button::Status::Hovered | button::Status::Pressed);
        let disabled = matches!(status, button::Status::Disabled);
        let (bg, fg, radius) = match kind {
            Kind::Quiet => (
                if over {
                    rgb(0xecebe7)
                } else {
                    Color::TRANSPARENT
                },
                rgb(INK),
                10.0,
            ),
            Kind::Selected => (rgb(if over { 0xe2e1dc } else { 0xe9e8e3 }), rgb(INK), 10.0),
            Kind::Chip => (rgb(if over { 0xf4f3ef } else { 0xffffff }), rgb(INK), 24.0),
            Kind::Dark => (rgb(if over { 0x3c3b38 } else { INK }), Color::WHITE, 12.0),
            Kind::Send => (
                rgb(if over { 0xdc4d18 } else { ORANGE }),
                Color::WHITE,
                28.0,
            ),
            Kind::Danger => (rgb(if over { 0x92241e } else { RED }), Color::WHITE, 11.0),
        };
        button::Style {
            background: Some(if disabled && matches!(kind, Kind::Dark | Kind::Danger) {
                rgb(0xa6a59f).into()
            } else {
                bg.into()
            }),
            text_color: if disabled && matches!(kind, Kind::Quiet | Kind::Chip) {
                rgb(0x99978f)
            } else {
                fg
            },
            border: Border {
                color: rgb(LINE),
                radius: radius.into(),
                width: if matches!(kind, Kind::Chip) { 1.0 } else { 0.0 },
            },
            ..Default::default()
        }
    })
}

fn short(value: &str, max: usize) -> String {
    let mut chars = value
        .chars()
        .map(|ch| if ch.is_whitespace() { ' ' } else { ch });
    let mut label: String = chars.by_ref().take(max).collect();
    if chars.next().is_some() {
        label.push('…');
    }
    label
}

fn labeled(path: &str, label: &'static str) -> Element<'static, Msg> {
    row![icon(path), text(label).size(14)]
        .spacing(8)
        .align_y(Center)
        .into()
}

fn subtle(label: &str) -> iced::widget::Text<'_> {
    text(label).size(13).color(rgb(MUTED))
}

impl Studio {
    pub(super) fn theme(&self) -> Theme {
        Theme::custom(
            "Loom".into(),
            iced::theme::Palette {
                background: rgb(PAPER),
                text: rgb(INK),
                primary: rgb(ORANGE),
                success: rgb(0x27805a),
                danger: rgb(RED),
            },
        )
    }

    fn sidebar_view(&self, editable: bool) -> Element<'_, Msg> {
        let brand = row![
            ribbon(30, false),
            text("Loom Studio").font(bold()).size(19),
            Space::with_width(Fill),
            action(icon(PANEL), Kind::Quiet)
                .padding(7)
                .on_press(Msg::Sidebar)
        ]
        .spacing(8)
        .align_y(Center);

        let new_chat = action(
            row![
                symbol("M12 5V19M5 12H19", 19, 0xffffff),
                text("Nouvelle discussion").size(14)
            ]
            .spacing(11)
            .align_y(Center),
            Kind::Dark,
        )
        .padding([12, 14])
        .width(Fill)
        .on_press_maybe(editable.then_some(Msg::New));

        let search = container(
            row![
                icon(SEARCH),
                text_input("Rechercher", &self.search)
                    .padding(0)
                    .size(14)
                    .style(bare_input)
                    .on_input(Msg::Search),
            ]
            .spacing(10)
            .align_y(Center),
        )
        .padding([11, 13])
        .style(|_| card(0xffffff, 11.0, true));

        let mut history = column![].spacing(3).width(Fill);
        let mut found = false;
        for (i, chat) in self.store.chats.iter().enumerate().rev() {
            if !self.matches(chat) {
                continue;
            }
            found = true;
            let selected = i == self.active && !self.settings;
            let label = row![
                symbol(MESSAGE, 16, if selected { INK } else { MUTED }),
                text(short(&chat.title, 24))
                    .size(14)
                    .wrapping(iced::widget::text::Wrapping::WordOrGlyph)
            ]
            .align_y(Center)
            .spacing(10);
            history = history.push(
                action(
                    label,
                    if selected {
                        Kind::Selected
                    } else {
                        Kind::Quiet
                    },
                )
                .width(Fill)
                .on_press_maybe(editable.then_some(Msg::Select(i))),
            );
        }
        if !found {
            history = history.push(container(subtle("Aucun résultat")).padding(10));
        }

        let manage = row![
            action(labeled(PEN, "Renommer"), Kind::Quiet)
                .padding([8, 6])
                .on_press_maybe(editable.then_some(Msg::Rename)),
            Space::with_width(Fill),
            action(labeled(TRASH, "Supprimer"), Kind::Quiet)
                .padding([8, 6])
                .on_press_maybe(editable.then_some(Msg::Delete)),
        ]
        .align_y(Center);

        let preference = action(
            labeled(SLIDERS, "Paramètres"),
            if self.settings {
                Kind::Selected
            } else {
                Kind::Quiet
            },
        )
        .width(Fill)
        .on_press_maybe(editable.then_some(Msg::Settings));

        container(
            column![
                brand,
                Space::with_height(4),
                new_chat,
                search,
                Space::with_height(10),
                container(subtle("Discussions")).padding([0, 10]),
                scrollable(history).height(Fill),
                manage,
                container(Space::with_height(1))
                    .width(Fill)
                    .style(|_| card(LINE, 0.0, false)),
                preference,
            ]
            .spacing(10),
        )
        .width(258)
        .height(Fill)
        .padding(16)
        .style(|_| card(BAR, 0.0, false))
        .into()
    }

    fn header_view(&self, editable: bool) -> Element<'_, Msg> {
        let mut line = row![].spacing(8).align_y(Center);
        if !self.sidebar {
            line = line.push(action(icon(PANEL), Kind::Quiet).on_press(Msg::Sidebar));
        }
        let model = self.store.settings.model.trim();
        let name = if model.is_empty() {
            "Choisir un modèle".to_owned()
        } else {
            short(model, 25)
        };
        let trigger = row![text(name).size(16).font(bold()), icon("M6 9L12 15L18 9")]
            .align_y(Center)
            .spacing(8);
        let (status, dot) = if self.discovering {
            ("Détection…", MUTED)
        } else if self.busy {
            ("Génération locale", ORANGE)
        } else if self.connected {
            ("Moteur local connecté", 0x25835c)
        } else {
            ("Moteur déconnecté", MUTED)
        };
        let indicator = container(Space::new(8, 8)).style(move |_| card(dot, 4.0, false));
        line.push(action(trigger, Kind::Quiet).on_press_maybe(editable.then_some(Msg::Settings)))
            .push(Space::with_width(Fill))
            .push(indicator)
            .push(subtle(status))
            .into()
    }

    fn composer(&self) -> Element<'_, Msg> {
        let draft = &self.store.chats[self.active].draft;
        let mut input = text_input("Posez une question à Loom…", draft)
            .id(text_input::Id::new("composer"))
            .on_input(Msg::Draft)
            .padding([5, 6])
            .size(17)
            .style(bare_input);
        let ready = !self.busy && !draft.trim().is_empty();
        if ready {
            input = input.on_submit(Msg::Send);
        }
        let submit = if self.busy {
            action(
                row![
                    symbol("M7 7H17V17H7Z", 17, 0xffffff),
                    text("Arrêter").size(14)
                ]
                .align_y(Center)
                .spacing(6),
                Kind::Dark,
            )
            .on_press(Msg::Stop)
        } else {
            action(symbol("M12 20V4M5 11L12 4L19 11", 22, 0xffffff), Kind::Send)
                .padding(10)
                .on_press_maybe(ready.then_some(Msg::Send))
        };
        let hint = if self.busy {
            "Vous pouvez préparer la suite."
        } else {
            "Entrée pour envoyer"
        };
        container(
            column![
                input,
                row![
                    Space::with_width(5),
                    subtle(hint),
                    Space::with_width(Fill),
                    submit
                ]
                .align_y(Center),
            ]
            .spacing(18),
        )
        .padding(15)
        .width(Fill)
        .style(elevated)
        .into()
    }

    fn orb(&self, size: u16) -> Element<'static, Msg> {
        if self.animates() {
            if let Some(frame) = &self.motion.frame {
                return iced::widget::image::Image::new(frame.clone())
                    .width(size)
                    .height(size)
                    .into();
            }
        }
        ribbon(size, true)
    }

    fn welcome(&self) -> Element<'_, Msg> {
        let can_seed = self.store.chats[self.active].draft.trim().is_empty();
        let mut prompts = row![].spacing(9);
        for (path, title, seed) in [
            (PEN, "Écrire", "Aide-moi à rédiger "),
            (CODE, "Coder", "Aide-moi à programmer "),
            (CHART, "Analyser", "Analyse le texte suivant "),
            (BOOK, "Apprendre", "Explique-moi simplement "),
        ] {
            prompts = prompts.push(
                action(
                    row![
                        symbol(
                            path,
                            17,
                            match path {
                                PEN => 0xd36132,
                                CODE => 0x6275d6,
                                CHART => 0x248568,
                                _ => 0x9464c2,
                            }
                        ),
                        text(title).size(14)
                    ]
                    .spacing(8)
                    .align_y(Center),
                    Kind::Chip,
                )
                .padding([9, 13])
                .on_press_maybe(can_seed.then_some(Msg::Prompt(seed.into()))),
            );
        }
        let hero = column![
            self.orb(133),
            text("Que voulez-vous créer ?").size(35).font(bold()),
            Space::with_height(1),
            self.composer(),
            prompts,
            Space::with_height(14),
        ]
        .spacing(19)
        .align_x(Center)
        .width(Fill);
        container(container(hero).max_width(THREAD).width(Fill))
            .center_x(Fill)
            .center_y(Fill)
            .into()
    }

    fn conversation(&self) -> Element<'_, Msg> {
        let turns = &self.store.chats[self.active].messages;
        let mut thread = column![].width(Fill).spacing(22).padding([18, 0]);
        for (index, turn) in turns.iter().enumerate() {
            let from_user = turn.role == "user";
            let mut tools = row![action(labeled(COPY, "Copier"), Kind::Quiet)
                .padding([5, 6])
                .on_press(Msg::Copy(turn.content.clone()))]
            .spacing(6)
            .align_y(Center);
            if index + 1 == turns.len() && !self.busy && self.can_retry() {
                let retry = if from_user {
                    "Réessayer"
                } else {
                    "Régénérer"
                };
                tools = tools.push(
                    action(labeled(AGAIN, retry), Kind::Quiet)
                        .padding([5, 6])
                        .on_press(Msg::Retry),
                );
            }
            let message = text(&turn.content)
                .wrapping(iced::widget::text::Wrapping::WordOrGlyph)
                .size(16)
                .line_height(iced::widget::text::LineHeight::Relative(1.48));
            if from_user {
                let bubble = container(message)
                    .max_width(570)
                    .padding([12, 17])
                    .style(|_| card(0xf0efea, 18.0, false));
                thread = thread.push(
                    container(
                        column![bubble, tools]
                            .align_x(iced::Alignment::End)
                            .spacing(4),
                    )
                    .width(Fill)
                    .align_x(iced::alignment::Horizontal::Right),
                );
            } else {
                let byline = row![ribbon(22, false), text("Loom").size(15).font(bold())]
                    .spacing(8)
                    .align_y(Center);
                thread = thread.push(column![byline, message, tools].spacing(8));
            }
        }
        if self.busy {
            thread = thread.push(
                row![self.orb(74), subtle("Loom prépare sa réponse…")]
                    .spacing(8)
                    .align_y(Center),
            );
        }
        let transcript = container(container(thread).width(Fill).max_width(THREAD))
            .padding([0, 10])
            .center_x(Fill);
        let composer = container(container(self.composer()).width(Fill).max_width(THREAD))
            .padding([0, 10])
            .center_x(Fill);
        column![
            scrollable(transcript)
                .id(scrollable::Id::new("thread"))
                .height(Fill),
            composer,
        ]
        .spacing(16)
        .height(Fill)
        .into()
    }

    fn preferences(&self) -> Element<'_, Msg> {
        let settings = &self.edit;
        let endpoint = text_input("http://127.0.0.1:11434", &settings.endpoint)
            .size(15)
            .style(field)
            .padding(12)
            .on_input(Msg::Endpoint);
        let refresh = action(
            labeled(
                AGAIN,
                if self.discovering {
                    "Détection…"
                } else {
                    "Actualiser"
                },
            ),
            Kind::Chip,
        )
        .on_press_maybe((!self.discovering).then_some(Msg::Discover));
        let model = text_input("Nom du modèle installé", &settings.model)
            .size(15)
            .style(field)
            .padding(12)
            .on_input(Msg::Model);
        let mut form = column![
            text("Paramètres").font(bold()).size(30),
            subtle("Loom utilise votre serveur Ollama local. Aucun modèle n’est fourni."),
            Space::with_height(6),
            text("Adresse du serveur").font(bold()).size(14),
            row![endpoint, refresh].spacing(10).align_y(Center),
            Space::with_height(4),
            text("Modèle").font(bold()).size(14),
            model,
        ]
        .spacing(12)
        .width(Fill);
        if !self.models.is_empty() {
            let mut models = column![].spacing(4).width(Fill);
            for name in &self.models {
                let kind = if name == &settings.model {
                    Kind::Selected
                } else {
                    Kind::Quiet
                };
                models = models.push(
                    action(text(name).size(14), kind)
                        .width(Fill)
                        .on_press(Msg::Model(name.clone())),
                );
            }
            form = form.push(subtle("Modèles détectés")).push(models);
        }
        let instruction = text_input(
            "Ex. Réponds en français et donne un exemple.",
            &settings.instruction,
        )
        .size(15)
        .style(field)
        .padding(12)
        .on_input(Msg::Instruction);
        form = form
            .push(Space::with_height(4))
            .push(
                text("Instructions système (facultatif)")
                    .font(bold())
                    .size(14),
            )
            .push(instruction)
            .push(
                iced::widget::checkbox("Réduire les animations", self.still_edit)
                    .on_toggle(Msg::Still)
                    .size(18)
                    .text_size(14),
            );
        let controls = row![
            Space::with_width(Fill),
            action(text("Annuler").size(14), Kind::Quiet).on_press(Msg::Settings),
            action(text("Enregistrer").size(14), Kind::Dark).on_press(Msg::SaveSettings),
        ]
        .spacing(10)
        .align_y(Center);
        let form = container(form).width(Fill).max_width(640).padding([14, 12]);
        column![
            scrollable(container(form).center_x(Fill)).height(Fill),
            container(
                container(controls)
                    .width(Fill)
                    .max_width(640)
                    .padding([0, 12])
            )
            .center_x(Fill),
        ]
        .spacing(14)
        .height(Fill)
        .into()
    }

    fn confirmation(&self) -> Element<'_, Msg> {
        let cancel = action(text("Annuler").size(14), Kind::Quiet).on_press(Msg::Cancel);
        let mut controls = row![Space::with_width(Fill), cancel]
            .spacing(8)
            .align_y(Center);
        let mut dialog = column![].spacing(18).width(Fill);
        if let Some(value) = self.rename.as_ref() {
            let mut input = text_input("Titre de la discussion", value)
                .id(text_input::Id::new("title"))
                .style(field)
                .padding(12)
                .on_input(Msg::Title);
            let valid = !value.trim().is_empty();
            if valid {
                input = input.on_submit(Msg::SaveTitle);
            }
            dialog = dialog
                .push(text("Renommer la discussion").size(22).font(bold()))
                .push(input);
            controls = controls.push(
                action(text("Enregistrer").size(14), Kind::Dark)
                    .on_press_maybe(valid.then_some(Msg::SaveTitle)),
            );
        } else {
            let title = short(&self.store.chats[self.active].title, 64);
            dialog = dialog
                .push(text("Supprimer cette discussion ?").size(22).font(bold()))
                .push(
                    text(format!(
                        "« {title} » sera supprimée définitivement de votre historique local."
                    ))
                    .size(15),
                );
            controls = controls.push(
                action(text("Supprimer").size(14), Kind::Danger).on_press(Msg::ConfirmDelete),
            );
        }
        container(
            container(dialog.push(controls))
                .width(Fill)
                .max_width(470)
                .padding(26)
                .style(elevated),
        )
        .center_x(Fill)
        .center_y(Fill)
        .into()
    }

    pub(super) fn view(&self) -> Element<'_, Msg> {
        let dialog = self.rename.is_some() || self.confirm_delete;
        let editable = !self.busy && !dialog && !self.settings;
        let content = if dialog {
            self.confirmation()
        } else if self.settings {
            self.preferences()
        } else if self.store.chats[self.active].messages.is_empty() {
            self.welcome()
        } else {
            self.conversation()
        };
        let mut main = column![self.header_view(editable), content]
            .width(Fill)
            .height(Fill)
            .padding([18, 24])
            .spacing(13);
        if let Some(warning) = &self.storage_warning {
            main = main.push(container(text(warning).size(13).color(rgb(RED))).center_x(Fill));
        }
        if !self.status.is_empty() {
            main = main.push(container(subtle(&self.status)).center_x(Fill));
        }
        let mut layout = row![].height(Fill).width(Fill);
        if self.sidebar {
            layout = layout.push(self.sidebar_view(editable)).push(
                container(Space::with_width(1))
                    .height(Fill)
                    .style(|_| card(LINE, 0.0, false)),
            );
        }
        layout.push(main).into()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sidebar_labels_preserve_unicode_and_remove_line_breaks() {
        assert_eq!(short("Été\n2026", 8), "Été 2026");
        assert_eq!(short("À propos", 4), "À pr…");
    }

    #[test]
    fn construct_all_screens_without_a_server_or_window() {
        let mut studio = Studio::from_store(Store::default(), None);
        drop(studio.view());
        studio.settings = true;
        studio.models = vec!["local:latest".to_owned()];
        drop(studio.view());
        studio.settings = false;
        studio.rename = Some("Discussion".to_owned());
        drop(studio.view());
        studio.rename = None;
        studio.confirm_delete = true;
        drop(studio.view());
        studio.confirm_delete = false;
        studio.store.chats[0].messages.push(Turn {
            role: "user".into(),
            content: "Bonjour".into(),
        });
        studio.busy = true;
        drop(studio.view());
        studio.store.chats[0].messages.push(Turn {
            role: "assistant".into(),
            content: "Bonjour !".into(),
        });
        studio.busy = false;
        studio.sidebar = false;
        drop(studio.view());
    }
}
