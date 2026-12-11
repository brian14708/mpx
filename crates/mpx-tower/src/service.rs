use tower_service::Service;

use crate::{BoxError, ResponseBody};
use mpx_protocol::ModelRequest;

/// A Tower service that accepts model requests and returns gateway response bodies.
///
/// Timeout, concurrency-limit, retry, and continuation layers can use this
/// blanket alias without depending on a concrete gateway error type.
pub trait ModelService:
    Service<
        http::Request<ModelRequest>,
        Response = http::Response<ResponseBody>,
        Error: Into<BoxError>,
    >
{
}

impl<S> ModelService for S where
    S: Service<
            http::Request<ModelRequest>,
            Response = http::Response<ResponseBody>,
            Error: Into<BoxError>,
        >
{
}
