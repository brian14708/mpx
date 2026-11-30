use http::{HeaderValue, Method, header};
use topcoat::{
    context::context,
    router::{Body, RouteFn, response::Response},
};

pub(super) const ASSET_CACHE: HeaderValue =
    HeaderValue::from_static("public, max-age=31536000, immutable");

struct Asset {
    media_type: HeaderValue,
    bytes: &'static [u8],
}

pub(super) fn asset_route(
    path: &'static str,
    media_type: &'static str,
    bytes: &'static [u8],
) -> RouteFn {
    RouteFn::new(Method::GET, path, |cx, _| {
        Box::pin(async move {
            let asset = context::<Asset>(cx);
            let mut response = Response::new(Body::from(asset.bytes));
            let headers = response.headers_mut();
            headers.insert(header::CONTENT_TYPE, asset.media_type.clone());
            headers.insert(header::CACHE_CONTROL, ASSET_CACHE);
            Ok(response)
        })
    })
    .with(Asset {
        media_type: HeaderValue::from_static(media_type),
        bytes,
    })
}
