use crate::{Endpoint, Error, Result as CodecResult};
use mpx_model::{Protocol, ToolChoice};

mod ids;

pub(crate) use ids::{
    history_ids, resolve_history_ids, resolve_history_ids_with, resolve_reply_id,
    unique_tool_call_id,
};

impl Endpoint {
    /// Validates a mandatory choice against declarations the encoder can send.
    /// An unnamed entry is a hosted tool that can satisfy an unrestricted choice.
    pub(crate) fn validate_callable<'a>(
        &self,
        choice: Option<&ToolChoice>,
        offered: impl IntoIterator<Item = Option<&'a str>>,
    ) -> CodecResult<()> {
        if self.is_count_tokens() {
            return Ok(());
        }
        let callable = match choice {
            Some(ToolChoice::Required) => offered
                .into_iter()
                .any(|tool| tool.is_none_or(|name| !name.is_empty())),
            Some(ToolChoice::Named(name) | ToolChoice::NamedCustom(name)) => {
                !name.is_empty() && offered.into_iter().any(|tool| tool == Some(name))
            }
            Some(ToolChoice::AllowedFunctions {
                names,
                required: true,
            }) => offered
                .into_iter()
                .flatten()
                .any(|name| names.iter().any(|allowed| allowed == name)),
            _ => true,
        };
        if !callable {
            return Err(Error::invalid_request(
                self.protocol(),
                "required tool choice has no callable tools on the selected protocol",
            ));
        }
        Ok(())
    }
}

pub(crate) fn decode_output(
    parts: Vec<mpx_model::Block>,
    protocol: Protocol,
) -> crate::Result<mpx_model::ToolOutput> {
    mpx_model::ToolOutput::content(parts).map_err(|error| Error::InvalidRequest {
        protocol: Some(protocol),
        message: format!("tool result contains a {error}"),
    })
}
