{
  description = "mpx CLI and development environment";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  inputs.rust-overlay = {
    url = "github:oxalica/rust-overlay";
    inputs.nixpkgs.follows = "nixpkgs";
  };

  outputs =
    {
      self,
      nixpkgs,
      rust-overlay,
      ...
    }:
    let
      forEachSystem = nixpkgs.lib.genAttrs [
        "x86_64-linux"
        "aarch64-linux"
        "aarch64-darwin"
      ];

      pkgsFor = forEachSystem (
        system:
        import nixpkgs {
          inherit system;
          overlays = [ rust-overlay.overlays.default ];
        }
      );
    in
    {
      formatter = forEachSystem (system: nixpkgs.legacyPackages.${system}.nixfmt-tree);

      packages = forEachSystem (
        system:
        let
          pkgs = pkgsFor.${system};
          toolchain = pkgs.rust-bin.fromRustupToolchainFile ./rust-toolchain.toml;
          rustPlatform = pkgs.makeRustPlatform {
            cargo = toolchain;
            rustc = toolchain;
          };
          manifest = builtins.fromTOML (builtins.readFile ./Cargo.toml);

          mpx = rustPlatform.buildRustPackage (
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
          pkgs = pkgsFor.${system};
          mpx = self.packages.${system}.mpx;
        in
        {
          default = pkgs.mkShell {
            inputsFrom = [ mpx ];
            inherit (mpx) MPX_TAILWINDCSS;
            packages = [ pkgs.cargo-fuzz ];
          };
        }
      );
    };
}
