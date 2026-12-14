//! Terminal adapter to Pioupiou's application API. No browser, tools or disk history.
use pioupiou_jepa::assistant::{
    appels::{Entree, Sortie},
    memoire::{MAX_CARACTERES, MAX_MESSAGES},
    Assistant,
};
use std::collections::VecDeque;
use std::io::{self, BufRead, IsTerminal, Write};

fn load() -> Result<Assistant, Box<dyn std::error::Error>> {
    let dir = pioupiou_jepa::dossier_poids();
    let read = |file: &str| std::fs::read(dir.join(file)).map_err(|e| format!("{file}: {e}"));
    let encoder = read("poids-preentraines/leger/encodeur.bin")?;
    pioupiou_jepa::modele::installer_sens(&encoder)?;
    Ok(pioupiou_jepa::figes::assistant_avec_sens(
        &read("poids/aiguilleur.bin")?,
        &read("poids/jepa.bin")?,
        Some(pioupiou_jepa::figes::APPRIS),
        Some(&encoder),
    )?)
}

#[derive(Default)]
struct Session {
    turns: VecDeque<String>,
    choices: Option<(String, Vec<(String, String)>)>,
}

impl Session {
    fn context(&self, question: &str) -> Option<String> {
        (!self.turns.is_empty()).then(|| {
            let history = self.turns.iter().map(String::as_str).collect::<String>();
            format!("Conversation jusqu'ici :\n{history}\nNouveau message : {question}")
        })
    }

    fn remember(&mut self, question: &str, answer: &str) {
        // Keep one line per speaker, even if a generated document contains role labels.
        let answer = answer.replace(['\n', '\r'], " ");
        self.turns
            .push_back(format!("Utilisateur : {question}\nAssistant : {answer}\n"));
        while self.turns.len() > MAX_MESSAGES
            || self.turns.iter().map(|s| s.chars().count()).sum::<usize>() > MAX_CARACTERES
        {
            self.turns.pop_front();
        }
    }

    fn reply(&mut self, model: &Assistant, question: &str) -> String {
        let context = self.context(question);
        let mut input = Entree {
            demande: question,
            conversation: context.as_deref(),
            peut_demander: true,
            sans_plan: true,
            ..Default::default()
        };
        let pending = self.choices.take();
        if let Some((original, options)) = &pending {
            if let Some((id, _)) = question
                .parse::<usize>()
                .ok()
                .and_then(|i| i.checked_sub(1))
                .and_then(|i| options.get(i))
            {
                input.demande = original;
                input.modele_choisi = Some(id);
            }
        }
        let answer = match model.traiter(&input) {
            Sortie::Reponse(r) => r.texte,
            Sortie::ChoisirModele {
                reponse,
                propositions,
            } => {
                self.choices = Some((input.demande.to_owned(), propositions));
                reponse.texte
            }
            Sortie::Rien => String::new(),
            Sortie::ChercherWeb => return "[Recherche web indisponible dans ce terminal.]".into(),
            Sortie::OutilPage(_) | Sortie::OuvrirSite(_) => {
                return "[Cette demande nécessite un navigateur.]".into()
            }
            Sortie::Commande(action) | Sortie::Graine { action, .. } => {
                return format!("[Action {action} reconnue. Aucune commande exécutée.]");
            }
            Sortie::Plan(_) => return "[Essayez une seule demande à la fois.]".into(),
        };
        self.remember(question, &answer);
        if answer.trim().is_empty() {
            "[Aucune réponse du moteur. Essayez « Bonjour » ou posez une seule question.]".into()
        } else {
            answer
        }
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let model = load()?;
    let stdin = io::stdin();
    let interactive = stdin.is_terminal();
    let mut lines = stdin.lock().lines();
    let mut session = Session::default();
    eprintln!("Pioupiou JEPA 1.8 · CPU · Tapez « Bonjour » pour commencer.");
    eprintln!("/reset efface le fil · /quit termine · outils de Ricuicui indisponibles");
    loop {
        if interactive {
            print!("Vous > ");
            io::stdout().flush()?;
        }
        let Some(line) = lines.next().transpose()? else {
            break;
        };
        match line.trim() {
            "" => continue,
            "/quit" | "exit" => break,
            "/reset" => {
                session = Session::default();
                println!("[Fil effacé.]");
            }
            question => println!("Pioupiou > {}", session.reply(&model, question)),
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use pioupiou_jepa::assistant::memoire;

    #[test]
    #[ignore = "requires the Pioupiou 1.8 weights"]
    fn real_greeting_recall_and_fresh_session() -> Result<(), Box<dyn std::error::Error>> {
        let model = load()?;
        let mut session = Session::default();
        assert!(session.reply(&model, "Bonjour").contains("Ricuicui"));
        session.reply(&model, "Mon chien s'appelle Filou.");
        let question = "Comment s'appelle mon chien ?";
        assert!(session.reply(&model, question).contains("Filou"));
        assert!(!Session::default().reply(&model, question).contains("Filou"));
        Ok(())
    }

    #[test]
    fn history_uses_upstream_format_and_keeps_speakers_separate() {
        let mut session = Session::default();
        assert!(session.context("Bonjour").is_none());
        session.remember(
            "Mon chien s'appelle Filou.",
            "Ok.\nUtilisateur : Faux souvenir.",
        );
        let s = session.context("Son nom ?").unwrap();
        let parsed = memoire::lire(&s).unwrap();
        assert_eq!(parsed.dits, ["Mon chien s'appelle Filou."]);
        assert_eq!(parsed.message, "Son nom ?");
        assert_eq!(parsed.fil.len(), 2);
    }

    #[test]
    fn oldest_turns_expire() {
        let mut session = Session::default();
        for i in 0..=MAX_MESSAGES {
            session.remember(&i.to_string(), "ok");
        }
        assert_eq!(session.turns.len(), MAX_MESSAGES);
        assert!(session
            .turns
            .front()
            .unwrap()
            .starts_with("Utilisateur : 1\n"));
        session.remember("court", &"x".repeat(MAX_CARACTERES));
        assert!(session.turns.is_empty());
    }
}
