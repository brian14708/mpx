{
  description = "mpx CLI and development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.rust-overlay = {
    url = "github:oxalica/rust-overlay";
    inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      nixpkgs,
      rust-overlay,
      ...
    }:
    let
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];
      forEachSystem = nixpkgs.lib.genAttrs systems;
      pkgsFor = forEachSystem (system: nixpkgs.legacyPackages.${system});
      devPkgsFor = forEachSystem (
        system:
        import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        }
      );

      manifest = builtins.fromTOML (builtins.readFile ./Cargo.toml);
    in
    {
      formatter = forEachSystem (system: nixpkgs.legacyPackages.${system}.nixfmt-tree);

      packages = forEachSystem (
        system:
        let
          pkgs = pkgsFor.${system};
          mpx = pkgs.rustPlatform.buildRustPackage (
            finalAttrs:
            {
              pname = "mpx";
              inherit (manifest.workspace.package) version;

              src = pkgs.lib.fileset.toSource {
                root = ./.;
                fileset = pkgs.lib.fileset.unions [
                  ./Cargo.toml
                  ./Cargo.lock
                  ./crates
                ];
              };
              cargoLock.lockFile = ./Cargo.lock;
              cargoBuildFlags = [
                "--package"
                "mpx"
              ];
              cargoTestFlags = finalAttrs.cargoBuildFlags;

              # Use the SQLite and Zstd sources pinned by Cargo.lock.
              dontCargoUseSystemLibs = true;
              nativeBuildInputs = [ pkgs.tailwindcss_4 ];
              MPX_TAILWINDCSS = pkgs.lib.getExe pkgs.tailwindcss_4;

              meta.mainProgram = "mpx";
            }
            // pkgs.lib.optionalAttrs pkgs.stdenv.hostPlatform.isDarwin {
              # The launcher integration test starts a loopback listener.
              __darwinAllowLocalNetworking = true;
            }
          );
        in
        {
          inherit mpx;
          default = mpx;
        }
      );

      devShells = forEachSystem (
        system:
        let
          pkgs = devPkgsFor.${system};
          toolchain = pkgs.rust-bin.fromRustupToolchain {
            channel = "nightly-2026-12-07";
            profile = "minimal";
            components = [
              "clippy"
              "rust-analyzer"
              "rustfmt"
            ];
          };
        in
        {
          default = pkgs.mkShell {
            packages = [
              toolchain
              pkgs.cargo-fuzz
              pkgs.tailwindcss_4
            ];
            MPX_TAILWINDCSS = pkgs.lib.getExe pkgs.tailwindcss_4;
          };
        }
      );
    };
}
